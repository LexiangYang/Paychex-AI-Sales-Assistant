"""
Rolling, time-decaying pain state for the fast path.

The fast path produces a per-utterance score for every pain type.
Those per-utterance scores decay over time and blend via a max with
each new observation so:

  - A single strong utterance can fire the trigger immediately
    (if it is above the urgent threshold) OR
  - Multiple medium-strength utterances within the decay window can
    together push the rolling score over the main trigger threshold.

We also track a cooldown per pain type and a dedup bucket so the
same structured "recommendation card" does not fire twice in a row.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple


# Decay half-life in seconds: after this many seconds an observation's
# contribution halves. 45 s matches typical sales-call topical drift.
DEFAULT_HALF_LIFE_S = 45.0

# Rolling score required to fire the main trigger (not urgent).
DEFAULT_TRIGGER_THRESHOLD = 0.55

# Per-pain cooldown: do not re-fire for the same dominant pain within
# this window unless a new urgent phrase shows up.
DEFAULT_COOLDOWN_S = 25.0

# Urgent single-utterance threshold: an utterance this strong on its
# own should fire even from a cold start.
DEFAULT_URGENT_SCORE = 0.85


class RollingPainState:
    """Decaying per-pain scores + trigger policy."""

    def __init__(
        self,
        half_life_s: float = DEFAULT_HALF_LIFE_S,
        trigger_threshold: float = DEFAULT_TRIGGER_THRESHOLD,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        urgent_score: float = DEFAULT_URGENT_SCORE,
        window_utterances: int = 20,
    ):
        self.half_life_s = half_life_s
        self.trigger_threshold = trigger_threshold
        self.cooldown_s = cooldown_s
        self.urgent_score = urgent_score
        self.window_utterances = window_utterances

        self._scores: Dict[str, float] = {}
        self._last_seen_ts: Dict[str, float] = {}
        self._last_trigger_ts: Dict[str, float] = {}
        self._last_dedup_key: Optional[str] = None
        self._last_dedup_ts: float = 0.0

        # Transcript window used by the slow path LLM verifier/RAG call.
        self._window: Deque[Tuple[float, str, str]] = deque(maxlen=window_utterances)

    # --------------------------------------------------------
    # Decay math
    # --------------------------------------------------------

    def _decay_factor(self, elapsed_s: float) -> float:
        if elapsed_s <= 0.0:
            return 1.0
        return math.pow(0.5, elapsed_s / self.half_life_s)

    def _apply_decay(self, now: float) -> None:
        for pain in list(self._scores.keys()):
            elapsed = now - self._last_seen_ts.get(pain, now)
            self._scores[pain] = self._scores[pain] * self._decay_factor(elapsed)
            self._last_seen_ts[pain] = now
            if self._scores[pain] < 0.02:
                self._scores.pop(pain, None)
                self._last_seen_ts.pop(pain, None)

    # --------------------------------------------------------
    # Public API
    # --------------------------------------------------------

    def update(
        self,
        now: float,
        per_pain_scores: Dict[str, float],
        speaker: str,
        text: str,
    ) -> Dict[str, float]:
        """
        Fold a new per-pain score set into the rolling state and return
        the current rolling view.

        Combination rule per pain:
            rolling[p] = max(decayed[p], utt_score[p])

        This prevents a weak utterance from dragging down an already
        strong rolling score - pain signals accumulate, they don't
        average out.
        """
        self._apply_decay(now)
        for pain, utt_score in per_pain_scores.items():
            prev = self._scores.get(pain, 0.0)
            self._scores[pain] = max(prev, float(utt_score))
            self._last_seen_ts[pain] = now
        # Keep speaker/text window for slow path context.
        self._window.append((now, speaker, text))
        return dict(self._scores)

    def snapshot(self, now: Optional[float] = None) -> Dict[str, float]:
        """Return decayed scores without mutating state."""
        now_ts = now if now is not None else time.time()
        out: Dict[str, float] = {}
        for pain, score in self._scores.items():
            elapsed = now_ts - self._last_seen_ts.get(pain, now_ts)
            decayed = score * self._decay_factor(elapsed)
            if decayed >= 0.02:
                out[pain] = round(decayed, 3)
        return out

    def dominant_pain(self, now: Optional[float] = None) -> Tuple[Optional[str], float]:
        snap = self.snapshot(now)
        if not snap:
            return None, 0.0
        pain, score = max(snap.items(), key=lambda kv: kv[1])
        return pain, round(score, 3)

    def context_window(self, max_chars: int = 2000) -> str:
        """Return the tail of the rolling transcript suitable for LLM context."""
        pieces: List[str] = []
        total = 0
        for _ts, speaker, text in reversed(self._window):
            line = f"{speaker}: {text}"
            if total + len(line) + 1 > max_chars:
                break
            pieces.append(line)
            total += len(line) + 1
        return "\n".join(reversed(pieces))

    # --------------------------------------------------------
    # Trigger policy
    # --------------------------------------------------------

    def should_trigger(
        self,
        now: float,
        urgent_phrase: Optional[str] = None,
        last_utt_top_score: float = 0.0,
    ) -> Tuple[bool, str, Dict[str, object]]:
        """
        Decide whether to kick the slow path for a recommendation.

        Returns (fire, reason, debug_dict).
        """
        snap = self.snapshot(now)
        pain, score = (None, 0.0)
        if snap:
            pain, score = max(snap.items(), key=lambda kv: kv[1])

        debug: Dict[str, object] = {
            "dominant_pain": pain,
            "dominant_score": score,
            "rolling": snap,
            "last_utt_top_score": round(float(last_utt_top_score), 3),
            "urgent_phrase": urgent_phrase,
        }

        # 1. Urgent override: explicit buying/switching phrase.
        if urgent_phrase:
            debug["cooldown_state"] = "bypassed_by_urgent"
            return True, f"urgent_phrase:{urgent_phrase}", debug

        # 2. Urgent single utterance: one very strong hit.
        if last_utt_top_score >= self.urgent_score:
            debug["cooldown_state"] = "bypassed_by_single_utt"
            return True, "urgent_single_utterance", debug

        # 3. Below main threshold: stay quiet.
        if pain is None or score < self.trigger_threshold:
            debug["cooldown_state"] = "below_threshold"
            return False, "below_threshold", debug

        # 4. Cooldown on dominant pain.
        last_fire = self._last_trigger_ts.get(pain, 0.0)
        if now - last_fire < self.cooldown_s:
            debug["cooldown_state"] = "in_cooldown"
            debug["cooldown_remaining_s"] = round(self.cooldown_s - (now - last_fire), 2)
            return False, "cooldown", debug

        debug["cooldown_state"] = "ready"
        return True, "rolling_over_threshold", debug

    def dedup_check_and_record(
        self,
        card_fields: Dict[str, object],
        now: float,
        dedup_window_s: float = 60.0,
    ) -> Tuple[bool, str]:
        """
        Deduplicate near-identical recommendation cards. Returns
        (is_duplicate, dedup_key_hex).
        """
        seed = "|".join(
            [
                str(card_fields.get("platform", "")),
                str(card_fields.get("dominant_pain", "")),
                ",".join(sorted(str(s) for s in card_fields.get("services", []))),
            ]
        )
        key = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:16]
        if (
            self._last_dedup_key == key
            and (now - self._last_dedup_ts) <= dedup_window_s
        ):
            return True, key
        self._last_dedup_key = key
        self._last_dedup_ts = now
        return False, key

    def record_trigger(self, now: float, pain: Optional[str]) -> None:
        if pain is not None:
            self._last_trigger_ts[pain] = now
