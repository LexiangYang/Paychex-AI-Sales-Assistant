"""
Replay evaluation for the two-tier streaming voice pipeline.

Two evaluation modes:

  segment  - legacy: chunks the transcript into fixed-size segments and
             runs the lexical pain detector + mapper.
             (Kept so we can see the "before" numbers for comparison.)

  utterance - new: walks the transcript utterance by utterance, drives
              the fast-path scorer (score_utterance_fast), a live
              RollingPainState with decay, and records each trigger
              decision.

Both modes write a combined JSON report to disk so we can tune
thresholds offline before ever running live audio.

Usage:
  python voice_replay_eval.py
  python voice_replay_eval.py --no-embeddings
  python voice_replay_eval.py --output voice_phase_v3_eval.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from rolling_state import RollingPainState

load_dotenv()
from voice_pipeline_policy import (
    detect_pain_signals,
    detect_urgent,
    map_pains_to_categories,
    score_utterance_fast,
)


SEGMENT_TURNS = 8


# ============================================================
# Transcript parsing
# ============================================================

_TURN_RE = re.compile(r"^(?P<speaker>[^()]+?)(?:\s*\(.*?\))?\s*:\s*(?P<text>.*)$")


def _parse_turns(text: str) -> List[Tuple[str, str]]:
    """
    Parse transcript lines into (speaker, text) tuples.
    Accepts forms like:
        "Sales Rep (0:00:04): Hi there"
        "Prospect: Hello."
    Speakers containing 'rep' are considered rep; everything else
    (prospect, customer, caller) is treated as customer.
    """
    turns: List[Tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _TURN_RE.match(line)
        if not m:
            continue
        speaker_raw = m.group("speaker").strip().lower()
        content = m.group("text").strip()
        if not content:
            continue
        if any(tok in speaker_raw for tok in ("rep", "sales", "agent")):
            speaker = "rep"
        else:
            speaker = "customer"
        turns.append((speaker, content))
    return turns


def _segment_texts_by_turns(turns: List[Tuple[str, str]], size: int) -> List[str]:
    flat = [f"{sp}: {tx}" for sp, tx in turns]
    return ["\n".join(flat[i : i + size]) for i in range(0, len(flat), size)]


# ============================================================
# Segment-level evaluation (legacy / comparison)
# ============================================================

def eval_segment_mode(path: Path, segment_turns: int) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    turns = _parse_turns(text)
    segments = _segment_texts_by_turns(turns, segment_turns)

    total_detected = 0
    total_high_conf = 0
    mapped_count = 0
    detail: List[Dict[str, Any]] = []

    for idx, segment in enumerate(segments, start=1):
        pains = detect_pain_signals(segment)
        pain_scores = {p["event_type"]: p["confidence"] for p in pains}
        mapped = map_pains_to_categories(pain_scores, segment)
        max_pain_conf = max([p["confidence"] for p in pains] or [0.0])
        max_map_conf = max([m["mapping_confidence"] for m in mapped] or [0.0])
        ready = bool(max_pain_conf >= 0.55 and max_map_conf >= 0.55)

        total_detected += len(pains)
        if max_pain_conf >= 0.55:
            total_high_conf += 1
        if mapped:
            mapped_count += 1

        detail.append(
            {
                "segment_index": idx,
                "pain_labels": [p["event_type"] for p in pains],
                "max_pain_confidence": round(max_pain_conf, 3),
                "mapped_categories": [m["category"] for m in mapped],
                "max_mapping_confidence": round(max_map_conf, 3),
                "ready_for_rag": ready,
            }
        )

    return {
        "transcript": str(path),
        "mode": "segment",
        "turn_count": len(turns),
        "segment_count": len(segments),
        "total_detected_signals": total_detected,
        "segments_with_pain_ge_0_55": total_high_conf,
        "segments_with_mapping": mapped_count,
        "details": detail,
    }


# ============================================================
# Utterance-level evaluation (new fast path)
# ============================================================

def eval_utterance_mode(
    path: Path,
    use_embeddings: bool,
    exemplars=None,  # pain_exemplars.ExemplarEmbeddings | None
    embed_fn=None,   # Callable[[str], np.ndarray] | None
) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    turns = _parse_turns(text)

    # Simulated wall-clock: advance ~6 s per utterance so decay behaves naturally.
    # (Real timings are not in the canned transcripts.)
    t0 = time.time()
    rolling = RollingPainState()
    triggers: List[Dict[str, Any]] = []
    per_utt: List[Dict[str, Any]] = []

    for i, (speaker, utt) in enumerate(turns):
        now = t0 + i * 6.0

        if speaker != "customer":
            rolling._window.append((now, speaker, utt))
            continue

        utt_emb = None
        if use_embeddings and embed_fn is not None:
            try:
                utt_emb = embed_fn(utt)
            except Exception:
                utt_emb = None

        latest = score_utterance_fast(utt, utt_emb, exemplars)
        per_pain = {p: float(entry["utt_score"]) for p, entry in latest.items()}
        rolling.update(now, per_pain, speaker, utt)

        urgent = detect_urgent(utt)
        last_utt_top = max(per_pain.values() or [0.0])
        fire, reason, debug = rolling.should_trigger(
            now=now,
            urgent_phrase=urgent,
            last_utt_top_score=last_utt_top,
        )

        per_utt.append(
            {
                "i": i,
                "speaker": speaker,
                "text": utt[:160],
                "latest_scores": {k: v["utt_score"] for k, v in latest.items()},
                "rolling": rolling.snapshot(now),
                "fire": fire,
                "reason": reason,
            }
        )

        if fire:
            dominant_pain, dominant_score = rolling.dominant_pain(now)
            triggers.append(
                {
                    "i": i,
                    "speaker": speaker,
                    "text": utt[:240],
                    "reason": reason,
                    "dominant_pain": dominant_pain,
                    "dominant_score": dominant_score,
                    "rolling": debug.get("rolling", {}),
                }
            )
            rolling.record_trigger(now, dominant_pain)

    return {
        "transcript": str(path),
        "mode": "utterance",
        "use_embeddings": use_embeddings,
        "turn_count": len(turns),
        "customer_turns": sum(1 for sp, _ in turns if sp == "customer"),
        "trigger_count": len(triggers),
        "triggers": triggers,
        "details": per_utt,
    }


# ============================================================
# Entry point
# ============================================================

def _collect_transcripts(sample_dir: Path) -> List[Path]:
    return sorted(
        p for p in sample_dir.glob("*.txt")
        if re.search(r"transcript", p.name, re.IGNORECASE)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay evaluation for the fast-path voice pipeline")
    parser.add_argument("--sample-dir", default="sample data", help="Path to sample transcript directory")
    parser.add_argument("--output", default="voice_phase_v3_eval.json", help="Output JSON path")
    parser.add_argument("--segment-turns", type=int, default=SEGMENT_TURNS, help="Turns per segment")
    parser.add_argument("--no-embeddings", action="store_true",
                        help="Skip semantic exemplar embeddings (lexical-only fast path)")
    args = parser.parse_args()

    sample_dir = Path(args.sample_dir)
    files = _collect_transcripts(sample_dir)
    if not files:
        raise RuntimeError(f"No transcript files found under: {sample_dir}")

    exemplars = None
    embed_fn = None
    if not args.no_embeddings:
        try:
            from pain_exemplars import embed_utterance, load_exemplar_embeddings  # lazy
            exemplars = load_exemplar_embeddings()
            embed_fn = embed_utterance
        except Exception as err:
            print(f"[replay] embeddings unavailable, falling back to lexical-only: {err}")
            exemplars = None
            embed_fn = None

    segment_reports = [eval_segment_mode(p, args.segment_turns) for p in files]
    utterance_reports = [
        eval_utterance_mode(p, use_embeddings=(embed_fn is not None),
                            exemplars=exemplars, embed_fn=embed_fn)
        for p in files
    ]

    # Aggregate
    total_triggers = sum(r["trigger_count"] for r in utterance_reports)
    total_customer_turns = sum(r["customer_turns"] for r in utterance_reports)

    summary = {
        "sample_dir": str(sample_dir),
        "segment_turns": args.segment_turns,
        "transcript_count": len(files),
        "use_embeddings": embed_fn is not None,
        "aggregate_utterance": {
            "total_customer_turns": total_customer_turns,
            "total_triggers": total_triggers,
            "trigger_rate": (total_triggers / total_customer_turns) if total_customer_turns else 0.0,
        },
        "segment_reports": segment_reports,
        "utterance_reports": utterance_reports,
    }

    Path(args.output).write_text(
        json.dumps(summary, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )
    print(
        f"Saved replay evaluation to {args.output} "
        f"({total_triggers} triggers across {total_customer_turns} customer turns)"
    )


if __name__ == "__main__":
    main()
