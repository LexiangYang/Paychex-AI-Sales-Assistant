"""
Voice-first Paychex recommendation agent (two-tier streaming).

Architecture
============
Mic + (optional) loopback
  -> Voxtral realtime STT (per-stream async iterator)
  -> finalized utterance
  -> FAST PATH (per utterance, pure Python + embeddings):
        * score_utterance_fast(lex + sem + corroboration)
        * update RollingPainState
        * if should_trigger(), enqueue a slow-path job
  -> SLOW PATH (background asyncio.Task):
        * LLM verifier (async, non-blocking)
        * run_agent_from_voice_fast(voice_payload, company_metadata,
                                    vectorstore, llm, catalog)
          called via asyncio.to_thread so it never blocks the STT loop
        * print structured recommendation card + append to trigger_trace.jsonl

The STT loop NEVER calls an LLM synchronously. The audio queue size is
generous (600 chunks = ~12 s) so a slow slow-path call cannot starve
the microphone.

The pipeline supports two modes:
    --mode single   : one mic input (face-to-face or single-speaker test)
    --mode dual     : rep mic + WASAPI loopback (for VoIP softphones on Windows)

Environment:
    MISTRAL_API_KEY=...
    OPENAI_API_KEY=...
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
import time
from contextlib import suppress
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from audio_sources import MicSource, LoopbackSource
from pain_exemplars import (
    ExemplarEmbeddings,
    PAIN_TYPES,
    embed_utterance,
    load_exemplar_embeddings,
)
from product_links import load_product_link_map, lookup_link
from rag_agent import (
    SUPPORTED_INDUSTRIES,
    load_product_catalog,
    load_vectorstore,
    run_agent_from_voice_fast,
)
from rolling_state import RollingPainState
from voice_pipeline_policy import (
    detect_urgent,
    map_pains_to_categories,
    score_utterance_fast,
)

load_dotenv()


# ============================================================
# Configuration
# ============================================================

MODEL_RT = "voxtral-mini-transcribe-realtime-2602"
SAMPLE_RATE = 16000
BLOCK_MS = 20
TARGET_STREAMING_DELAY_MS = 480
TRIGGER_TRACE_PATH = "trigger_trace.jsonl"

# How long to wait (seconds) with no new transcription delta before we
# treat the buffered partial as a finalized utterance. Voxtral's
# "transcribe-realtime" model streams continuous deltas and does not
# always emit an explicit done/final event, so we enforce our own
# utterance boundary on silence.
SILENCE_FINALIZE_S = 1.5

# LLM verifier threshold. Even if the fast path fires, we gate the
# (more expensive) full RAG call behind a short async LLM confirmation.
VERIFIER_CONFIDENCE_MIN = 0.60


# ============================================================
# Helpers
# ============================================================

def _event_type_name(event: object) -> str:
    return (getattr(event, "type", "") or event.__class__.__name__ or "").lower()


def _event_text(event: object) -> str:
    text = getattr(event, "text", None)
    if isinstance(text, str):
        return text
    delta = getattr(event, "delta", None)
    if isinstance(delta, str):
        return delta
    return ""


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _append_trace(entry: Dict[str, Any]) -> None:
    try:
        with open(TRIGGER_TRACE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=True) + "\n")
    except Exception as err:
        print(f"[trace] write error: {err}")


# ============================================================
# Shared rolling state (thread-safe enough for single event loop)
# ============================================================

class PipelineState:
    def __init__(self) -> None:
        self.rolling = RollingPainState()
        self.catalog_text = ""
        self.catalog_categories: List[str] = []
        self.vectorstore = None
        self.llm: Optional[ChatOpenAI] = None
        self.exemplars: Optional[ExemplarEmbeddings] = None
        self.company_metadata: Dict[str, str] = {}
        # (normalized_name, original_name, link) tuples for post-hoc link
        # resolution on emitted platform / service names.
        self.product_link_entries: List[tuple] = []
        self.slow_path_inflight = 0  # crude backpressure counter


# ============================================================
# Slow path (LLM verifier + RAG)
# ============================================================

VERIFIER_PROMPT = """You are a realtime gate for a sales recommendation agent.

You are given the last ~20 utterances from a live sales call and the
fast-path pain scores the system just computed.

Decide:
(a) Is there a REAL pain point the rep could act on right now, and
(b) Is the customer likely receptive to a recommendation right now?

Return STRICT JSON only (no markdown, no prose, a single JSON object):
{{
  "go": true,
  "confidence": 0.0,
  "primary_pain": "pricingPain|servicePain|manualProcessPain|compliancePain|integrationPain|none",
  "one_line_reason": "..."
}}

Rolling pain scores (decayed, 0-1): {rolling}
Fast-path trigger reason: {trigger_reason}

Recent transcript (customer + rep):
{transcript}
"""


async def _run_verifier(
    state: PipelineState,
    trigger_reason: str,
    rolling: Dict[str, float],
    transcript: str,
) -> Dict[str, Any]:
    """Ask the LLM whether this trigger is real. Fully async."""
    if state.llm is None:
        return {"go": True, "confidence": 0.8, "primary_pain": "", "one_line_reason": "llm unavailable"}

    prompt = VERIFIER_PROMPT.format(
        rolling=json.dumps(rolling, ensure_ascii=True),
        trigger_reason=trigger_reason,
        transcript=transcript or "(no transcript)",
    )
    try:
        response = await state.llm.ainvoke(prompt)
        raw = response.content if isinstance(response.content, str) else ""
        data = _parse_json_object(raw)
        return {
            "go": bool(data.get("go", False)),
            "confidence": float(data.get("confidence", 0.0) or 0.0),
            "primary_pain": str(data.get("primary_pain", "")),
            "one_line_reason": str(data.get("one_line_reason", "")),
        }
    except Exception as err:
        print(f"[verifier] error: {err}")
        return {"go": False, "confidence": 0.0, "primary_pain": "", "one_line_reason": f"verifier_error:{err}"}


def _parse_json_object(raw: str) -> Dict[str, Any]:
    """Best-effort JSON object extraction: strips markdown fences and finds
    the outermost {...} block before parsing."""
    if not isinstance(raw, str):
        return {}
    text = raw.strip()
    if text.startswith("```"):
        # remove opening fence line (```json or ```)
        nl = text.find("\n")
        if nl >= 0:
            text = text[nl + 1 :]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < 0 or end <= start:
        return {}
    try:
        return json.loads(text[start : end + 1])
    except Exception:
        return {}


def _build_voice_payload(
    rolling_snapshot: Dict[str, float],
    latest_scores: Dict[str, Dict[str, Any]],
    transcript_window: str,
    dominant_pain: Optional[str],
    mapped_categories: List[Dict[str, Any]],
    trigger_reason: str,
    verifier: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Shape of the dict expected by rag_agent.run_agent_from_voice_fast.
    """
    detected_signals = []
    for pain_type, entry in latest_scores.items():
        utt_score = float(entry.get("utt_score", 0.0))
        evidence = list(entry.get("evidence", []))
        rolling_score = float(rolling_snapshot.get(pain_type, 0.0))
        effective = max(utt_score, rolling_score)
        if effective < 0.4:
            continue
        detected_signals.append(
            {
                "type": pain_type,
                "confidence": round(effective, 3),
                "evidence": evidence[:3],
                "priority": "high" if effective >= 0.7 else "medium",
            }
        )
    detected_signals.sort(key=lambda s: s["confidence"], reverse=True)

    return {
        "segment_id": f"utt_{int(time.time())}",
        "timestamp": _now_iso(),
        "transcript_window": transcript_window,
        "detected_signals": detected_signals,
        "pain_summary": {
            "top_pains": [s["type"] for s in detected_signals[:3]],
            "overall_pain_confidence": round(
                max([s["confidence"] for s in detected_signals] or [0.0]),
                3,
            ),
        },
        "mapped_categories": mapped_categories,
        "missing_info": [],
        "next_best_question": "",
        "trigger_reason": trigger_reason,
        "verifier": verifier,
        "dominant_pain": dominant_pain,
    }


async def _slow_path_worker(
    state: PipelineState,
    trigger_reason: str,
    rolling_snapshot: Dict[str, float],
    latest_scores: Dict[str, Dict[str, Any]],
    transcript_window: str,
    dominant_pain: Optional[str],
    mapped_categories: List[Dict[str, Any]],
) -> None:
    """Runs as its own asyncio.Task. Never blocks the STT loop."""
    state.slow_path_inflight += 1
    t_start = time.time()
    try:
        # 1. Cheap LLM verifier (async, non-blocking).
        verifier = await _run_verifier(
            state, trigger_reason, rolling_snapshot, transcript_window
        )
        if not verifier["go"] or verifier["confidence"] < VERIFIER_CONFIDENCE_MIN:
            print(
                f"\n[slow-path] verifier declined (conf={verifier['confidence']:.2f}): "
                f"{verifier.get('one_line_reason', '')}"
            )
            _append_trace(
                {
                    "ts": _now_iso(),
                    "stage": "verifier_declined",
                    "trigger_reason": trigger_reason,
                    "rolling": rolling_snapshot,
                    "verifier": verifier,
                }
            )
            return

        voice_payload = _build_voice_payload(
            rolling_snapshot=rolling_snapshot,
            latest_scores=latest_scores,
            transcript_window=transcript_window,
            dominant_pain=dominant_pain,
            mapped_categories=mapped_categories,
            trigger_reason=trigger_reason,
            verifier=verifier,
        )

        # 2. Run RAG in a thread - run_agent_from_voice_fast uses sync
        #    LLM/vectorstore calls internally.
        result = await asyncio.to_thread(
            run_agent_from_voice_fast,
            voice_payload,
            state.company_metadata,
            state.vectorstore,
            state.llm,
            state.catalog_text,
        )

        # 2b. Deterministic link enrichment. The fast-path LLM doesn't
        #     emit URLs (hallucination risk), so we resolve each emitted
        #     platform / service name against the product CSV here.
        _enrich_links(result, state.product_link_entries)

        # 3. Dedup near-identical cards.
        card_fields = {
            "platform": result.get("platform", {}).get("name", ""),
            "dominant_pain": dominant_pain or "",
            "services": [s.get("name", "") for s in result.get("services", [])],
        }
        is_dup, dedup_key = state.rolling.dedup_check_and_record(card_fields, time.time())
        if is_dup:
            print(f"\n[slow-path] duplicate card suppressed ({dedup_key})")
            _append_trace(
                {
                    "ts": _now_iso(),
                    "stage": "dedup_suppressed",
                    "trigger_reason": trigger_reason,
                    "dedup_key": dedup_key,
                }
            )
            return

        state.rolling.record_trigger(time.time(), dominant_pain)
        latency = round(time.time() - t_start, 2)
        _render_card(result, trigger_reason, verifier, latency)
        _append_trace(
            {
                "ts": _now_iso(),
                "stage": "card_emitted",
                "trigger_reason": trigger_reason,
                "rolling": rolling_snapshot,
                "verifier": verifier,
                "latency_s": latency,
                "card": {
                    "platform": result.get("platform", {}),
                    "services": result.get("services", []),
                    "talking_point": result.get("talking_point", ""),
                    "ask_next": result.get("ask_next", ""),
                },
            }
        )
    except Exception as err:
        print(f"\n[slow-path] error: {err}")
        _append_trace(
            {
                "ts": _now_iso(),
                "stage": "slow_path_error",
                "trigger_reason": trigger_reason,
                "error": repr(err),
            }
        )
    finally:
        state.slow_path_inflight = max(0, state.slow_path_inflight - 1)


def _enrich_links(result: Dict[str, Any], link_entries: List[tuple]) -> None:
    """Resolve platform and service names to URLs from the product CSV.

    Mutates `result` in place. Skips silently if no match passes the
    fuzzy threshold -- showing no link is better than showing a wrong one.
    """
    if not link_entries:
        return
    platform = result.get("platform") or {}
    if isinstance(platform, dict):
        name = platform.get("name", "")
        if name and not platform.get("link"):
            resolved = lookup_link(name, link_entries)
            if resolved:
                platform["link"] = resolved
    for svc in result.get("services", []) or []:
        if not isinstance(svc, dict):
            continue
        name = svc.get("name", "")
        if name and not svc.get("link"):
            resolved = lookup_link(name, link_entries)
            if resolved:
                svc["link"] = resolved


def _render_card(result: Dict[str, Any], trigger_reason: str, verifier: Dict[str, Any], latency_s: float) -> None:
    print()
    print("=" * 64)
    print("           LIVE RECOMMENDATION")
    print("=" * 64)
    platform = result.get("platform", {}) or {}
    print(f"Platform: {platform.get('name', '')}")
    if platform.get("reasoning"):
        print(f"  Why    : {platform['reasoning']}")
    if platform.get("link"):
        print(f"  Link   : {platform['link']}")
    services = result.get("services", []) or []
    if services:
        print("Services:")
        for i, svc in enumerate(services, start=1):
            print(f"  {i}. {svc.get('name', '')} - {svc.get('reason', '')}")
            if svc.get("link"):
                print(f"     Link: {svc['link']}")
    if result.get("talking_point"):
        print(f'Say    : "{result["talking_point"]}"')
    if result.get("ask_next"):
        print(f"Ask    : {result['ask_next']}")
    print("=" * 64)
    # Softened trigger debug line -- sits BELOW the card, in dim gray on
    # terminals that honor ANSI SGR (no-op on plain terminals).
    dim_open, dim_close = "\033[2m", "\033[0m"
    short_reason = (trigger_reason or "").replace("_", "-") or "trigger"
    print(
        f"{dim_open}~ {short_reason} | verifier {verifier.get('confidence', 0):.2f} "
        f"| {latency_s:.1f}s{dim_close}"
    )
    print()


# ============================================================
# Fast path: per-utterance scoring + trigger decision
# ============================================================

async def _handle_customer_utterance(
    state: PipelineState,
    text: str,
    speaker: str,
) -> None:
    """Called for every finalized customer utterance."""
    now = time.time()
    text = text.strip()
    if not text:
        return

    # 1. Embed utterance (threaded so we never block the loop).
    try:
        utt_emb = await asyncio.to_thread(embed_utterance, text)
    except Exception as err:
        print(f"[embed] error: {err}")
        utt_emb = None

    # 2. Fast scoring (pure Python).
    latest = score_utterance_fast(text, utt_emb, state.exemplars)

    # 3. Update rolling state.
    per_pain = {p: float(entry["utt_score"]) for p, entry in latest.items()}
    rolling_snapshot = state.rolling.update(now, per_pain, speaker, text)

    # 4. Urgent detection (overrides thresholds).
    urgent_phrase = detect_urgent(text)

    # 5. Trigger decision.
    last_utt_top = max(per_pain.values() or [0.0])
    fire, reason, debug = state.rolling.should_trigger(
        now=now,
        urgent_phrase=urgent_phrase,
        last_utt_top_score=last_utt_top,
    )

    # 6. Trace every utterance.
    _append_trace(
        {
            "ts": _now_iso(),
            "stage": "utterance",
            "speaker": speaker,
            "text": text,
            "latest_scores": latest,
            "rolling": state.rolling.snapshot(now),
            "trigger_fire": fire,
            "trigger_reason": reason,
            "trigger_debug": debug,
        }
    )

    if not fire:
        return

    # 7. Compute category mapping for the slow path.
    mapped_categories = map_pains_to_categories(per_pain, text)

    # 8. Pull transcript window for LLM context.
    transcript = state.rolling.context_window()
    dominant_pain, _ = state.rolling.dominant_pain(now)

    # 9. Backpressure: if too many slow-path workers in flight, skip.
    if state.slow_path_inflight >= 2:
        print(f"[fast-path] dropping trigger, {state.slow_path_inflight} slow-path tasks already running")
        return

    # 10. Fire-and-forget slow path.
    asyncio.create_task(
        _slow_path_worker(
            state=state,
            trigger_reason=reason,
            rolling_snapshot=state.rolling.snapshot(now),
            latest_scores=latest,
            transcript_window=transcript,
            dominant_pain=dominant_pain,
            mapped_categories=mapped_categories,
        ),
        name=f"slow_path:{reason}",
    )


# ============================================================
# Voxtral stream driver
# ============================================================

async def _drive_voxtral_stream(
    mistral,
    source,
    speaker_label: str,
    state: PipelineState,
    stop_event: asyncio.Event,
) -> None:
    """
    Drive one Voxtral realtime stream from one audio source.

    On connection drop, logs and reconnects after a short backoff.
    Customer-side utterances go into the fast path; rep-side utterances
    just update transcript context so the verifier sees them.
    """
    from mistralai.client.models.audioformat import AudioFormat  # late import

    audio_format = AudioFormat(encoding="pcm_s16le", sample_rate=SAMPLE_RATE)
    partial_tokens: List[str] = []
    in_utterance = False  # whether we've already printed the speaker prefix for this utt

    async def _flush_utterance(reason: str) -> None:
        nonlocal partial_tokens, in_utterance
        utt = "".join(partial_tokens).strip()
        partial_tokens = []
        if in_utterance:
            print()  # newline to close the live-printed line
            in_utterance = False
        if not utt:
            return
        if speaker_label == "customer":
            await _handle_customer_utterance(state, utt, "customer")
        else:
            state.rolling._window.append((time.time(), "rep", utt))
            _append_trace(
                {
                    "ts": _now_iso(),
                    "stage": "utterance",
                    "speaker": "rep",
                    "text": utt,
                    "finalize_reason": reason,
                }
            )

    async with source as src:
        while not stop_event.is_set():
            try:
                stream = mistral.audio.realtime.transcribe_stream(
                    audio_stream=src.stream(stop_event),
                    model=MODEL_RT,
                    audio_format=audio_format,
                    target_streaming_delay_ms=TARGET_STREAMING_DELAY_MS,
                )
                # Manual iteration so we can add a silence-based timeout
                # for synthetic utterance finalization.
                it = stream.__aiter__()
                while not stop_event.is_set():
                    try:
                        event = await asyncio.wait_for(
                            it.__anext__(),
                            timeout=SILENCE_FINALIZE_S,
                        )
                    except asyncio.TimeoutError:
                        # No new delta for SILENCE_FINALIZE_S -> treat as end of utterance.
                        if partial_tokens:
                            await _flush_utterance("silence_timeout")
                        continue
                    except StopAsyncIteration:
                        break

                    kind = _event_type_name(event)
                    text = _event_text(event)

                    if text:
                        if not in_utterance:
                            print(f"[{speaker_label}] ", end="", flush=True)
                            in_utterance = True
                        partial_tokens.append(text)
                        print(text, end="", flush=True)

                    is_done_like = (
                        "done" in kind
                        or "final" in kind
                        or bool(getattr(event, "is_final", False))
                    )
                    if is_done_like and partial_tokens:
                        await _flush_utterance("model_final_event")
            except asyncio.CancelledError:
                raise
            except (RuntimeError, OSError) as err:
                # Mistral websocket can drop; reconnect.
                msg = str(err).lower()
                if stop_event.is_set():
                    return
                if "connection is closed" in msg or "closed" in msg or "reset" in msg or "refused" in msg:
                    await _flush_utterance("connection_drop")
                    # Voxtral's realtime socket idles out fairly often.
                    # Reconnect silently - printing every time is just noise.
                    _append_trace(
                        {
                            "ts": _now_iso(),
                            "stage": "voxtral_reconnect",
                            "speaker": speaker_label,
                            "error": str(err),
                        }
                    )
                    await asyncio.sleep(1.0)
                    continue
                print(f"[{speaker_label}] stream error: {err}")
                await asyncio.sleep(1.0)
                continue
            except Exception as err:
                print(f"[{speaker_label}] unexpected error: {err}")
                if stop_event.is_set():
                    return
                await asyncio.sleep(1.0)
                continue


# ============================================================
# Mode runners
# ============================================================

async def run_single_channel_mode(
    mistral,
    state: PipelineState,
    stop_event: asyncio.Event,
) -> None:
    """One mic, treat everything as the customer side."""
    mic = MicSource()
    print("Single-channel mode: listening on default mic (treat as customer side).")
    print("Press Ctrl+C to stop.\n")
    await _drive_voxtral_stream(mistral, mic, "customer", state, stop_event)


async def run_dual_channel_mode(
    mistral,
    state: PipelineState,
    stop_event: asyncio.Event,
) -> None:
    """Rep mic + WASAPI loopback in parallel."""
    rep_mic = MicSource()
    customer_loopback = LoopbackSource()
    print("Dual-channel mode:")
    print("  rep      -> default microphone")
    print("  customer -> WASAPI loopback of default speaker/headphones")
    print("Press Ctrl+C to stop.\n")

    tasks = [
        asyncio.create_task(
            _drive_voxtral_stream(mistral, rep_mic, "rep", state, stop_event),
            name="voxtral:rep",
        ),
        asyncio.create_task(
            _drive_voxtral_stream(mistral, customer_loopback, "customer", state, stop_event),
            name="voxtral:customer",
        ),
    ]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for t in pending:
            t.cancel()
        for t in done:
            try:
                t.result()
            except Exception as err:
                print(f"[dual] task {t.get_name()} error: {err}")
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await asyncio.gather(*tasks, return_exceptions=True)


# ============================================================
# Main entry
# ============================================================

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Voice-first Paychex recommendation agent (two-tier streaming)."
    )
    parser.add_argument("--mode", choices=["single", "dual"], default="single",
                        help="single: one mic. dual: rep mic + WASAPI loopback (Windows VoIP).")
    parser.add_argument("--company-name", default="Acme Co.")
    parser.add_argument("--employee-count", default="50")
    parser.add_argument("--industry", default="Other")
    parser.add_argument("--state", default="NY")
    parser.add_argument("--current-provider", default="unknown")
    parser.add_argument("--paychex-status", default="prospect")
    parser.add_argument("--company-config", default=None,
                        help="Optional JSON file with company_metadata fields.")
    parser.add_argument("--no-prompt", action="store_true",
                        help="Skip the interactive pre-call customer info prompt "
                             "(use CLI args / --company-config only).")
    parser.add_argument("--no-exemplars", action="store_true",
                        help="Skip loading exemplar embeddings (lexical-only fast path).")
    return parser.parse_args()


def _prompt_for_company_metadata(prefill: Dict[str, str]) -> Dict[str, str]:
    """Walk the sales rep through entering customer info before the call starts.

    CLI args / --company-config values are used as a silent fallback when
    the rep presses Enter on a field, so this function remains additive
    on top of the existing config surface.
    """
    print()
    print("=" * 64)
    print("           PRE-CALL CUSTOMER INFO")
    print("=" * 64)
    print()

    def _ask(label: str, key: str) -> None:
        try:
            answer = input(f"{label}: ").strip()
        except EOFError:
            answer = ""
        if answer:
            prefill[key] = answer

    _ask("Company name", "company_name")
    _ask("Employee count", "employee_count")

    # Industry: numbered pick from SUPPORTED_INDUSTRIES or free text.
    print()
    print("Supported industries:")
    for i, ind in enumerate(SUPPORTED_INDUSTRIES, 1):
        print(f"  {i}. {ind}")
    try:
        ind_raw = input("Industry (number or name): ").strip()
    except EOFError:
        ind_raw = ""
    if ind_raw:
        if ind_raw.isdigit():
            idx = int(ind_raw) - 1
            if 0 <= idx < len(SUPPORTED_INDUSTRIES):
                prefill["industry"] = SUPPORTED_INDUSTRIES[idx]
        else:
            # Case-insensitive match against the supported list; else accept as-is.
            match = next(
                (s for s in SUPPORTED_INDUSTRIES if s.lower() == ind_raw.lower()),
                None,
            )
            prefill["industry"] = match or ind_raw
    print()

    _ask("State (2-letter)", "state")
    _ask("Current payroll/HR provider", "current_provider")
    _ask("Paychex status (prospect/client/former)", "paychex_status")

    print()
    print("-" * 64)
    print("Starting call with:")
    print(
        f"  {prefill['company_name']}  |  {prefill['employee_count']} employees  |  "
        f"{prefill['industry']}  |  {prefill['state']}"
    )
    print(
        f"  Currently on: {prefill['current_provider']}  |  "
        f"Paychex status: {prefill['paychex_status']}"
    )
    print("-" * 64)
    print()
    return prefill


def _load_company_metadata(args: argparse.Namespace) -> Dict[str, str]:
    meta: Dict[str, str] = {
        "company_name": args.company_name,
        "employee_count": str(args.employee_count),
        "industry": args.industry,
        "state": args.state,
        "current_provider": args.current_provider,
        "paychex_status": args.paychex_status,
    }
    if args.company_config:
        try:
            with open(args.company_config, "r", encoding="utf-8") as f:
                meta.update(json.load(f))
        except Exception as err:
            print(f"[config] failed to load {args.company_config}: {err}")
    if not args.no_prompt:
        meta = _prompt_for_company_metadata(meta)
    return meta


def _install_stop_handler(stop_event: asyncio.Event, loop: asyncio.AbstractEventLoop) -> None:
    """Windows-safe Ctrl+C handler."""
    def _handler(*_args):
        loop.call_soon_threadsafe(stop_event.set)

    if sys.platform == "win32":
        # ProactorEventLoop does not support add_signal_handler.
        signal.signal(signal.SIGINT, _handler)
    else:
        with suppress(NotImplementedError):
            loop.add_signal_handler(signal.SIGINT, stop_event.set)


async def async_main(args: argparse.Namespace) -> None:
    openai_api_key = os.getenv("OPENAI_API_KEY")
    mistral_api_key = os.getenv("MISTRAL_API_KEY")
    if not openai_api_key:
        raise RuntimeError("Missing OPENAI_API_KEY. Put it in .env or the environment.")
    if not mistral_api_key:
        raise RuntimeError("Missing MISTRAL_API_KEY. Put it in .env or the environment.")

    from mistralai.client import Mistral  # late import keeps startup fast

    state = PipelineState()
    state.vectorstore = load_vectorstore()
    state.catalog_text = load_product_catalog("Paychex_Products_With_Links.csv")
    state.product_link_entries = load_product_link_map("Paychex_Products_With_Links.csv")
    state.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    state.company_metadata = _load_company_metadata(args)

    if args.no_exemplars:
        print("[pain_exemplars] skipped (lexical-only fast path)")
        state.exemplars = None
    else:
        # Pre-warm exemplar embeddings so the first utterance is fast.
        state.exemplars = await asyncio.to_thread(load_exemplar_embeddings)

    mistral = Mistral(api_key=mistral_api_key)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    _install_stop_handler(stop_event, loop)

    try:
        if args.mode == "dual":
            await run_dual_channel_mode(mistral, state, stop_event)
        else:
            await run_single_channel_mode(mistral, state, stop_event)
    finally:
        stop_event.set()
        # Give pending slow-path tasks a moment to drain/cleanup.
        await asyncio.sleep(0.1)
        # Cancel any stragglers.
        pending = [t for t in asyncio.all_tasks(loop) if t is not asyncio.current_task() and not t.done()]
        for t in pending:
            t.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await asyncio.gather(*pending, return_exceptions=True)


def main() -> None:
    args = _parse_args()
    try:
        asyncio.run(async_main(args))
    except KeyboardInterrupt:
        # Secondary safety net - the SIGINT handler should have already
        # set the stop_event and drained cleanly.
        print("\nStopped by Ctrl+C.")
    except Exception as err:
        print(f"[fatal] {err}")
        raise


if __name__ == "__main__":
    main()
