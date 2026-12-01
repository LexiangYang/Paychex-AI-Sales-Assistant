[README.md](https://github.com/user-attachments/files/35690352/README.md)
# Voice-Enabled Product Recommendation Agent

Real-time AI assistant that listens to live sales conversations and surfaces grounded product recommendations from a vectorized knowledge base. Built as a university capstone project in partnership with **Paychex**.

> **Demo result:** < 3 s end-to-end latency from customer utterance to an on-screen recommendation card, grounded in 4,713 product-knowledge chunks across 187 Paychex products.

---
## My Role & Contributions

I contributed to this project as a Data Science and Business Analytics student at the University of Rochester, working collaboratively with my teammates and Paychex stakeholders.

- **Problem Discovery:** Interviewed five sales representatives to identify customer pain points and understand real-world sales workflows.
- **Product Development:** Contributed to the development of a voice-enabled, RAG-based product recommendation system.
- **Knowledge Base:** Contributed to building a vectorized knowledge base containing 4,713 product-knowledge chunks across 187 Paychex products.
- **Stakeholder Collaboration:** Communicated regularly with Paychex product and sales teams to refine requirements and align technical solutions with business needs.
- **Demonstration & Evaluation:** Led product demonstrations and solution evaluation, translating technical capabilities into practical business value.

This repository is a fork of the original team repository, preserving our collaborative work and development history.

## What it does

1. **Listens** to a live call on two audio channels (rep mic + customer loopback) — or a single channel for face-to-face demos.
2. **Transcribes** each channel independently via **Mistral Voxtral Realtime** STT over a persistent WebSocket.
3. **Scores** every customer utterance in the fast path (<50 ms) for pain signals using a hybrid of
   - order-preserving fuzzy lexical matching against a curated pain dictionary, and
   - cosine similarity against pre-embedded exemplar phrases (`text-embedding-3-small`).
4. **Tracks** a time-decaying rolling state per pain type (45 s half-life) so short mentions don't trigger, but sustained or urgent signals do.
5. **Triggers** a slow-path RAG pipeline (`gpt-4o-mini` + Chroma) when confidence crosses a threshold — with an async LLM verifier, per-pain cooldowns, and card-level deduplication to avoid noise.
6. **Surfaces** a product recommendation card while the rep keeps talking (LLM calls are offloaded to `asyncio.to_thread`, so transcription never pauses).

## Architecture

```
┌──────────────┐   PCM 16 kHz    ┌────────────────────────┐   utterance   ┌──────────────────┐
│ Mic / WASAPI │ ──────────────▶ │ Voxtral Realtime (WS)  │ ────────────▶ │ Fast path (<50ms)│
│  loopback    │                 │  + silence finalizer   │               │  lex + semantic  │
└──────────────┘                 └────────────────────────┘               │  rolling state   │
                                                                          └────────┬─────────┘
                                                                                   │ fires
                                                                          ┌────────▼─────────┐
                                                                          │ Slow path (<3s)  │
                                                                          │ async verifier + │
                                                                          │ RAG over Chroma  │
                                                                          └────────┬─────────┘
                                                                                   ▼
                                                                            Recommendation card
```

Key design choices and rationale are explained in [`voice_phase_pipeline_v3_plan.pdf`](voice_phase_pipeline_v3_plan.pdf).

## Repository layout

| File / folder | Purpose |
|---|---|
| `voice_rag_agent.py` | Main entry point — orchestrates audio capture, STT, fast/slow paths, shutdown. |
| `voice_pipeline_policy.py` | Pain dictionary, fuzzy lexical matching, semantic scoring, category mapping. |
| `rolling_state.py` | Time-decaying per-pain score state, trigger thresholds, cooldowns, dedup. |
| `pain_exemplars.py` | ~25 realistic customer phrases per pain type, L2-normalized embeddings. |
| `audio_sources.py` | `MicSource` (sounddevice) and `LoopbackSource` (WASAPI via `soundcard`). |
| `rag_agent.py` | RAG pipeline: intent extraction → retrieval → recommendation generation. |
| `voice_replay_eval.py` | Offline utterance-level evaluator driven off `sample data/`. |
| `vectorize_products.py` / `add_products_to_chroma.py` | Build the Chroma knowledge base. |
| `paychex_scraper(1).py` / `clean_json.py` | Source-of-truth product scraping + cleaning. |
| `sample data/` | De-identified sample transcripts for replay testing. |

## Quick start

```bash
# 1. Clone and create a virtual env
git clone <this-repo>
cd m2
python -m venv .venv
.\.venv\Scripts\activate      # Windows
# source .venv/bin/activate   # macOS / Linux

# 2. Install
pip install -r requirements.txt

# 3. Configure keys
cp .env.example .env          # then fill in OPENAI_API_KEY and MISTRAL_API_KEY

# 4. Build the vector store (one-time, ~2 min)
python vectorize_products.py
python add_products_to_chroma.py

# 5. Run the live agent
# Single-channel (rep mic only, good for demo):
python voice_rag_agent.py --mode single

# Dual-channel (rep mic + system loopback, for live softphone calls):
python voice_rag_agent.py --mode dual
```

Press `Ctrl+C` to stop — shutdown is Windows-safe.

## Offline evaluation

Replay sample transcripts against the policy without hitting live audio:

```bash
python voice_replay_eval.py
```

This writes `voice_phase_v3_eval_lexical.json` with per-turn scores, trigger decisions, and reasons — useful for tuning thresholds.

## Observability

When the agent is running, every fast-path decision and slow-path card is appended to `trigger_trace.jsonl` with:

- latest lexical / semantic / combined scores per pain,
- rolling-state snapshot at trigger time,
- verifier verdict,
- end-to-end latency,
- the recommendation card that was shown.

## Requirements

- Python 3.11+
- Windows 10/11 for WASAPI loopback (`dual` mode). `single` mode works cross-platform.
- OpenAI API access (`gpt-4o-mini`, `text-embedding-3-small`)
- Mistral API access (`voxtral-mini-transcribe-realtime`)

## Notes on data & licensing

Product content (`paychex_products*.json`, `Paychex_Products_With_Links.csv`) is scraped from publicly available Paychex marketing pages for educational use as part of this capstone. Sponsor-proprietary materials (project charter, intro deck) are **not** included in this repo.

## Acknowledgements

Capstone sponsored by Paychex. Huge thanks to the sponsor team for the realistic problem scoping and frank product feedback during the live demo.
