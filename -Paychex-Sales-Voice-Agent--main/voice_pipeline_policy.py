"""
Policy utilities for the two-tier streaming voice pipeline.

Fast path (called on every finalized customer utterance):
    score_utterance_fast(utterance, exemplars)
        -> {pain_type: utt_score in [0, 1]}

    where
        utt_score = max(lex_score, sem_score) + small corroboration bonus

The fast path is intentionally independent of any "segment" concept.
The rolling decay state (see rolling_state.py) is what turns a
sequence of per-utterance scores into a trigger decision.

Mapping confidence is computed *independently* from pain confidence
via CATEGORY_KEYWORDS so we do not double-count the same signal.

This module stays pure / side-effect free so voice_replay_eval.py can
exercise it without any live audio or LLM calls.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np


# ============================================================
# Lexical dictionary (expanded with natural-language synonyms)
# ============================================================

PAIN_DICTIONARY: Dict[str, Dict[str, List[str]]] = {
    "pricingPain": {
        "positive_keywords": [
            "too expensive", "too much money", "way too much", "cost too high",
            "costs keep rising", "price keeps going up", "fees are high",
            "overpaying", "overpay", "overpriced",
            "need cheaper", "save money", "saving money", "cut costs",
            "reduce cost", "reducing cost", "budget pressure", "tight budget",
            "price increase", "pricing issue", "pricing problem",
            "nickel and dimed", "nickel and dime", "out of budget",
            "cannot afford", "can't afford", "cannot justify the cost",
            "not affordable", "more affordable", "sharpen the pencil",
            "cheaper option", "competitor quoted", "competitors quoted",
            "shopping around", "hit with a surcharge", "year end surcharge",
            "add on fees", "add-on fees", "hidden fees", "all in price",
            "margins cannot", "eating us alive",
            "bill keeps going up", "bill is going up", "bill went up again",
            "paying too much", "paying way too much",
            "additional charge", "additional charges", "additional fee", "additional fees",
            "extra charge", "extra charges", "extra fee", "extra fees",
            "as low as possible", "cost wise", "keep the cost down",
            "keep costs down", "watching our costs", "watching the cost",
            "lowest price", "best price",
        ],
        "supporting_keywords": [
            "comparison", "quote", "benchmark", "renewal pricing",
            "competing price", "invoice",
            "per employee fee", "per-employee fee", "cost per employee",
            "fedex charge", "fedex fee", "shipping charge",
        ],
        "negative_keywords": [
            "pricing is fine", "price is fine", "cost is fine",
            "happy with pricing", "no budget issue", "price is good",
        ],
    },
    "servicePain": {
        "positive_keywords": [
            "support is slow", "poor support", "hard to get help",
            "bad service", "terrible service", "service is terrible",
            "unresponsive", "errors", "mistakes", "messed up",
            "issues not resolved", "frustrated with support",
            "nobody picks up", "nobody picks up the phone",
            "nobody answers", "cannot reach a human", "can't reach a human",
            "leaves the company", "rep leaves", "rep changed",
            "payroll specialist changed", "account manager is",
            "passed around", "on hold for", "waited on hold",
            "filed it wrong", "filed our taxes wrong", "filed the 941 wrong",
            "direct deposit was late", "paychecks went out late",
            "do not call me back", "don't call me back",
            "help desk has no idea", "help desk is", "no ownership",
            "same problem over and over", "fed up with their service",
            "service has gone downhill", "response time is unacceptable",
            "different answer every time",
        ],
        "supporting_keywords": [
            "ticket", "escalation", "escalate", "response time",
            "follow-up delay", "follow up delay", "dedicated contact",
        ],
        "negative_keywords": [
            "support is great", "service is fine", "no service issues",
            "great support", "happy with support",
        ],
    },
    "manualProcessPain": {
        "positive_keywords": [
            "manual process", "manual processes", "by hand", "done by hand",
            "too much admin", "too much paperwork", "drowning in paperwork",
            "takes too long", "time-consuming", "time consuming",
            "spreadsheet", "excel sheet", "in an excel",
            "double entry", "duplicate entry", "duplicate data entry",
            "rekey", "rekeying", "copy the same info", "copy and paste",
            "repetitive task", "wasting time", "eats up my",
            "eats up a whole day", "eats up my monday",
            "paper timesheets", "paper checks", "print out reports",
            "hand me paper", "type them into",
            "four hour project", "whole day to run payroll",
            "no automation", "nothing is integrated",
            "manually filling out", "manually fill out",
            "i9 and w4", "i-9 and w-4", "onboarding takes",
            "chase people down", "bookkeeper spends",
            "it is all manual", "it's all manual", "everything is manual",
            "track pto in", "tip reporting is a manual",
            "paper files", "paper file", "still on paper", "still do it on paper",
            "do it by paper", "paper based", "paper-based",
            "big hassle", "whole hassle", "is a hassle", "just a hassle",
            "what a hassle", "hassle and", "it is a hassle", "it's a hassle",
            "whole lot of work", "takes forever",
        ],
        "supporting_keywords": [
            "onboarding takes long", "payroll takes hours", "hr admin burden",
            "time clock", "hours from paper", "bookkeeper", "paper",
        ],
        "negative_keywords": [
            "process is efficient", "workflow is fine", "no admin burden",
            "already automated", "already integrated",
        ],
    },
    "compliancePain": {
        "positive_keywords": [
            "compliance risk", "worried about compliance",
            "labor law", "new labor law", "regulation", "regulations",
            "penalty", "penalties", "audit", "audit time", "failed an audit",
            "fail an audit", "filing issue", "tax notice",
            "payroll tax notice", "irs notice", "notice from the irs",
            "policy risk", "legal risk", "wage and hour",
            "wage hour", "wage and hour complaint",
            "tax filing concern", "multi state tax", "multi-state tax",
            "aca reporting", "aca", "1099s correctly", "1099 correctly",
            "cobra notices", "eeo reporting", "osha",
            "hipaa compliance", "hipaa", "workers comp audit",
            "misclassifying", "misclassified", "classification",
            "pay transparency law", "paid leave rules",
            "cross fifty employees", "crossing 50 employees",
            "handbook is up to date", "got dinged on our last audit",
            "overtime rules", "staying on top of compliance",
        ],
        "supporting_keywords": [
            "state law", "federal requirement", "employee classification",
            "941", "940", "w-2", "w2", "1099",
        ],
        "negative_keywords": [
            "compliance is handled", "no compliance concerns",
            "already covered", "compliance is fine",
        ],
    },
    "integrationPain": {
        "positive_keywords": [
            "integration issue", "integration issues", "integration is broken",
            "integration is the biggest pain", "integration is a nightmare",
            "systems do not talk", "systems don't talk",
            "does not talk to", "doesn't talk to",
            "data does not sync", "data doesn't sync", "does not sync",
            "sync problems", "does not integrate", "doesn't integrate",
            "multiple systems", "five different vendors", "different vendors",
            "disconnected tools", "disconnected", "every system is its own silo",
            "silo", "silos", "import export", "manually bridge",
            "export a file", "csv every week", "upload a csv",
            "completely disconnected", "no single source of truth",
            "gl feed", "general ledger feed",
            "held together with duct tape", "duct tape",
            "entered in five different places", "enter in multiple places",
            "scheduling software to sync", "pos system does not talk",
            "quickbooks and my payroll", "api barely works",
            "want one system that handles everything",
            "integrated hris",
        ],
        "supporting_keywords": [
            "api", "connector", "platform mismatch", "benefits sync",
            "hris sync", "time clock does not integrate",
            "toast and adp", "quickbooks",
        ],
        "negative_keywords": [
            "integrations are fine", "systems are connected",
            "sync works well", "fully integrated",
        ],
    },
}


# ============================================================
# Category keywords (independent of pain scoring)
# ============================================================
# Mapping pain -> list of product *categories* is semantic (a payroll
# platform can address pricing, service, and manual process pains).
# Mapping confidence for a category is driven by independent keyword
# evidence in the utterance - NOT by the pain confidence itself.

PAIN_TO_CATEGORIES: Dict[str, List[str]] = {
    "pricingPain": ["Payroll", "HR", "PEO"],
    "manualProcessPain": ["Payroll", "Time & Attendance", "Onboarding"],
    "integrationPain": ["Payroll", "HR", "Benefits Administration"],
    "compliancePain": ["HR", "Compliance", "ACA"],
    "servicePain": ["Payroll", "HR", "PEO"],
}


CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "Payroll": [
        "payroll", "pay run", "direct deposit", "paychecks", "paycheck",
        "941", "w-2", "w2", "1099", "gross to net", "tax filing",
    ],
    "HR": [
        "hr", "human resources", "handbook", "onboarding", "i-9", "w-4",
        "employee file", "policy", "policies", "handbook",
    ],
    "PEO": [
        "peo", "co-employment", "full service hr", "outsource hr",
    ],
    "Time & Attendance": [
        "time clock", "timesheets", "schedule", "scheduling", "shifts",
        "punch in", "punch out", "pto", "time and attendance",
    ],
    "Onboarding": [
        "onboarding", "new hire", "i-9", "w-4", "new employee",
        "first day paperwork",
    ],
    "Benefits Administration": [
        "benefits", "health insurance", "401k", "401(k)", "retirement plan",
        "cobra", "dental", "vision", "hsa", "fsa",
    ],
    "Compliance": [
        "compliance", "audit", "labor law", "osha", "hipaa", "regulation",
        "penalty", "tax notice", "wage and hour", "misclassif",
    ],
    "ACA": [
        "aca", "affordable care act", "1095", "employer mandate",
    ],
}


# ============================================================
# Urgent phrases (force a trigger regardless of rolling score)
# ============================================================
URGENT_PHRASES: List[str] = [
    "we are switching providers", "we're switching providers",
    "we are leaving", "we're leaving",
    "i want to switch", "we need to switch",
    "we already gave notice", "cancel our contract",
    "tell me how you are different", "what makes you different",
    "what is the price", "what's the price",
    "send me a quote", "send me the pricing",
    "can you do it for less", "what can you do on price",
    "we are looking at other vendors", "we're looking at other vendors",
    "decision this week", "need to decide this week",
]


# ============================================================
# Normalization
# ============================================================

_STOPWORDS = frozenset({"a", "an", "the", "to", "for", "of", "in", "on", "at"})


def _norm(text: str) -> str:
    """Lowercase + collapse whitespace + strip simple punctuation noise."""
    text = text.lower()
    # Normalize smart quotes and common apostrophe forms.
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokens(text_norm: str) -> List[str]:
    """Tokens from a normalized text, dropping stopwords."""
    return [t for t in text_norm.split() if t and t not in _STOPWORDS]


def _fuzzy_contains(phrase: str, utt_tokens: List[str], max_gap: int = 2) -> bool:
    """
    Tokenized order-preserving match with small gap tolerance.

    All phrase tokens must appear in `utt_tokens` in order, with at most
    `max_gap` extra tokens between consecutive matches. This lets us
    match "nobody picks up the phone" inside "nobody ever picks up the
    phone when i call them" without resorting to a huge regex list.
    """
    phrase_norm = _norm(phrase)
    p_toks = _tokens(phrase_norm)
    if not p_toks:
        return False
    if not utt_tokens:
        return False

    idx = 0
    pos = -1
    for tok in p_toks:
        if idx >= len(utt_tokens):
            return False
        # Find tok starting at idx, within pos + 1 + max_gap.
        lookahead_end = min(len(utt_tokens), idx + max_gap + 1) if pos >= 0 else len(utt_tokens)
        found = -1
        for j in range(idx, lookahead_end):
            if utt_tokens[j] == tok:
                found = j
                break
        if found < 0:
            return False
        pos = found
        idx = found + 1
    return True


# ============================================================
# Lexical scoring (fast, cheap, explainable)
# ============================================================

def _phrase_hits(text_norm: str, utt_tokens: List[str], phrases: List[str]) -> List[str]:
    """Return the subset of phrases that match the utterance either as
    a direct substring (for short phrases) or via fuzzy token match."""
    hits: List[str] = []
    for p in phrases:
        if p in text_norm:
            hits.append(p)
            continue
        # Token-level fuzzy for longer natural-language phrases.
        p_toks = _tokens(_norm(p))
        if len(p_toks) >= 2 and _fuzzy_contains(p, utt_tokens):
            hits.append(p)
    return hits


def lexical_score(utterance: str, pain_type: str) -> Tuple[float, List[str]]:
    """
    Score a single utterance against one pain's lexicon.

    Returns (score in [0, 1], evidence phrase list).

    Scoring intent: a single strong positive hit should already cross
    a useful floor, two hits should be confident, three is near-max.
    Negative phrases strongly discount.
    """
    rule = PAIN_DICTIONARY.get(pain_type)
    if rule is None:
        return 0.0, []

    text_norm = _norm(utterance)
    utt_tokens = _tokens(text_norm)
    pos = _phrase_hits(text_norm, utt_tokens, rule["positive_keywords"])
    sup = _phrase_hits(text_norm, utt_tokens, rule["supporting_keywords"])
    neg = _phrase_hits(text_norm, utt_tokens, rule["negative_keywords"])

    # One strong positive -> 0.55. Two -> 0.75. Three+ -> 0.9.
    # Supporting phrases add 0.1 each up to +0.2.
    # Negative phrases subtract 0.4 each.
    base = 0.0
    if len(pos) >= 3:
        base = 0.9
    elif len(pos) == 2:
        base = 0.75
    elif len(pos) == 1:
        base = 0.55

    base += min(len(sup) * 0.1, 0.2)
    base -= min(len(neg) * 0.4, 0.8)
    score = max(0.0, min(1.0, base))
    return round(score, 3), (pos + sup)[:3]


# ============================================================
# Semantic scoring (uses cached exemplar embeddings)
# ============================================================

def semantic_score(
    utterance_embedding: Optional[np.ndarray],
    pain_type: str,
    exemplars,  # pain_exemplars.ExemplarEmbeddings
) -> float:
    """
    Cosine similarity between the utterance embedding and the best-matching
    exemplar for this pain type. Assumes both sides are L2-normalized.

    Returns a score in [0, 1]. We rescale similarity from a plausible
    minimum of 0.25 (unrelated) to 0.65 (strong match) to fill the
    [0, 1] range so it's comparable with the lexical score.
    """
    if utterance_embedding is None or exemplars is None:
        return 0.0
    if utterance_embedding.size == 0:
        return 0.0

    raw = exemplars.best_similarity(utterance_embedding, pain_type)
    # Rescale: 0.25 -> 0, 0.65+ -> 1. Below 0.25 is noise.
    low, high = 0.25, 0.65
    if raw <= low:
        return 0.0
    if raw >= high:
        return 1.0
    return round((raw - low) / (high - low), 3)


# ============================================================
# Combined fast-path scoring
# ============================================================

def score_utterance_fast(
    utterance: str,
    utterance_embedding: Optional[np.ndarray] = None,
    exemplars=None,  # pain_exemplars.ExemplarEmbeddings | None
) -> Dict[str, Dict[str, object]]:
    """
    Score a single finalized customer utterance against every pain type.

    Combination rule per pain:
        utt_score = max(lex_score, sem_score)
    Plus a small +0.05 corroboration bonus if BOTH signals agree
    (lex_score >= 0.5 AND sem_score >= 0.5).

    Returns:
        {
            pain_type: {
                "utt_score": float,
                "lex_score": float,
                "sem_score": float,
                "evidence": [str, ...],
            }
        }
    """
    result: Dict[str, Dict[str, object]] = {}
    for pain_type in PAIN_DICTIONARY.keys():
        lex, evidence = lexical_score(utterance, pain_type)
        sem = semantic_score(utterance_embedding, pain_type, exemplars) if exemplars else 0.0
        utt = max(lex, sem)
        if lex >= 0.5 and sem >= 0.5:
            utt = min(1.0, utt + 0.05)
        result[pain_type] = {
            "utt_score": round(utt, 3),
            "lex_score": round(lex, 3),
            "sem_score": round(sem, 3),
            "evidence": evidence,
        }
    return result


# ============================================================
# Urgent detection
# ============================================================

def detect_urgent(utterance: str) -> Optional[str]:
    """Return the matched urgent phrase if any, else None."""
    text_norm = _norm(utterance)
    for phrase in URGENT_PHRASES:
        if phrase in text_norm:
            return phrase
    return None


# ============================================================
# Mapping (pain -> categories) with independent confidence
# ============================================================

def _category_keyword_hits(utterance: str, category: str) -> int:
    keywords = CATEGORY_KEYWORDS.get(category, [])
    if not keywords:
        return 0
    text_norm = _norm(utterance)
    return sum(1 for kw in keywords if kw in text_norm)


def map_pains_to_categories(
    pain_scores: Dict[str, float],
    utterance: str,
    floor: float = 0.4,
) -> List[Dict[str, object]]:
    """
    For each pain type above `floor`, look up its candidate categories
    and compute a mapping_confidence from category-keyword hits in the
    current utterance. Mapping confidence is independent of pain score.

    mapping_confidence formula:
        0 hits -> 0.30 (weak default)
        1 hit  -> 0.55
        2 hits -> 0.75
        3+ hits-> 0.9
    """
    category_conf: Dict[str, float] = defaultdict(float)
    category_reasons: Dict[str, List[str]] = defaultdict(list)

    for pain_type, score in pain_scores.items():
        if score < floor:
            continue
        for category in PAIN_TO_CATEGORIES.get(pain_type, []):
            hits = _category_keyword_hits(utterance, category)
            if hits >= 3:
                conf = 0.9
            elif hits == 2:
                conf = 0.75
            elif hits == 1:
                conf = 0.55
            else:
                conf = 0.30
            if conf > category_conf[category]:
                category_conf[category] = conf
            category_reasons[category].append(f"{pain_type}(+{hits}kw)")

    mapped = [
        {
            "category": category,
            "mapping_confidence": round(conf, 3),
            "mapping_reason": "; ".join(category_reasons.get(category, [])) or "no direct keyword",
        }
        for category, conf in category_conf.items()
    ]
    mapped.sort(key=lambda x: x["mapping_confidence"], reverse=True)
    return mapped


# ============================================================
# Back-compat helpers (segment-level, used by voice_replay_eval)
# ============================================================

def detect_pain_signals(segment_text: str) -> List[dict]:
    """
    Back-compat wrapper: lexical-only pain scoring over a multi-line
    segment. Used by the segment-level replay path for comparison.
    The fast path (score_utterance_fast) is what the live pipeline uses.
    """
    results: List[dict] = []
    for pain_type in PAIN_DICTIONARY.keys():
        score, evidence = lexical_score(segment_text, pain_type)
        if score <= 0.0:
            continue
        results.append(
            {
                "event_type": pain_type,
                "confidence": score,
                "evidence_text": evidence,
                "action_priority": "high" if score >= 0.75 else "medium",
            }
        )
    results.sort(key=lambda x: x["confidence"], reverse=True)
    return results
