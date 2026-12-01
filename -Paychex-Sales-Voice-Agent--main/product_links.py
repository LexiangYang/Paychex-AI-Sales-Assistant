"""Deterministic product-name -> URL lookup for the live voice recommendation.

LLMs hallucinate URLs reliably, so the fast-path prompt does NOT ask the
model for links. Instead, after the LLM returns a service / platform name,
we resolve it here against Paychex_Products_With_Links.csv using three
fallback strategies:

    1. Exact normalized match.
    2. Bidirectional substring match (longer candidate wins).
    3. Token-set Jaccard fuzzy match (threshold 0.5).

Returns None when nothing matches confidently -- showing no link is always
better than showing a wrong link.
"""

from __future__ import annotations

import csv
import re
from typing import List, Optional, Tuple

_WORD_RE = re.compile(r"[a-z0-9]+")

# Tokens that carry no discriminative signal for Paychex product names.
# Stripped before fuzzy scoring so "Paychex Flex Payroll" and "Payroll"
# don't score 1/3 on trivial overlaps.
_STOPWORDS = {
    "paychex", "flex", "the", "and", "a", "an", "of", "for", "to",
    "with", "in", "on", "system", "services", "service", "solution",
    "solutions",
}

_MIN_TOKEN_JACCARD = 0.5


def _normalize(name: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    if not name:
        return ""
    return " ".join(_WORD_RE.findall(name.lower())).strip()


def _tokens(name: str) -> set:
    """Lowercased content tokens with stopwords and single-char tokens removed."""
    return {
        t for t in _WORD_RE.findall(name.lower())
        if t not in _STOPWORDS and len(t) > 1
    }


def load_product_link_map(csv_path: str) -> List[Tuple[str, str, str]]:
    """Load the product catalog and return (normalized_name, original_name, link) tuples.

    Rows without a Name or Relevant Link are skipped. The catalog is ~200
    entries, so a linear scan per lookup is fine.
    """
    entries: List[Tuple[str, str, str]] = []
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = (row.get("Name") or "").strip()
                link = (row.get("Relevant Link") or "").strip()
                if not name or not link:
                    continue
                entries.append((_normalize(name), name, link))
    except FileNotFoundError:
        print(f"[product_links] file not found: {csv_path}")
    except Exception as err:
        print(f"[product_links] load failed ({csv_path}): {err}")
    return entries


def lookup_link(query: str, entries: List[Tuple[str, str, str]]) -> Optional[str]:
    """Resolve `query` (service or platform name) to a URL, or None.

    Match order: exact -> substring -> token-set Jaccard (>= 0.5).
    """
    if not query or not entries:
        return None
    q_norm = _normalize(query)
    if not q_norm:
        return None

    # 1. Exact normalized match.
    for norm, _name, link in entries:
        if norm == q_norm:
            return link

    # 2. Bidirectional substring match -- prefer the candidate with the
    #    longest character overlap (stronger signal than partial fragments).
    best_substr: Optional[Tuple[int, str]] = None
    for norm, _name, link in entries:
        if not norm:
            continue
        if q_norm in norm or norm in q_norm:
            overlap = min(len(q_norm), len(norm))
            if best_substr is None or overlap > best_substr[0]:
                best_substr = (overlap, link)
    if best_substr is not None:
        return best_substr[1]

    # 3. Token-set Jaccard fallback.
    q_tok = _tokens(query)
    if not q_tok:
        return None
    best_jaccard = 0.0
    best_link: Optional[str] = None
    for _norm, name, link in entries:
        c_tok = _tokens(name)
        if not c_tok:
            continue
        inter = len(q_tok & c_tok)
        if inter == 0:
            continue
        union = len(q_tok | c_tok)
        score = inter / union
        if score > best_jaccard:
            best_jaccard = score
            best_link = link
    if best_link is not None and best_jaccard >= _MIN_TOKEN_JACCARD:
        return best_link
    return None
