"""
Exemplar customer phrases per pain type for the voice pipeline.

These are used to compute semantic similarity scores on each finalized
customer utterance. They are *realistic* phrasings that a prospect
would actually say on a sales call - not the polished keyword phrases
a product manager would write.

Design goals:
- ~25 phrases per pain type.
- Capture lexical, positional, and colloquial variants.
- Avoid overlap across pain types. When a phrase could belong to two
  pains (e.g. pricing vs. service), it goes under the one the
  prospect would feel most strongly.

At startup we embed these with OpenAIEmbeddings(text-embedding-3-small)
once and cache the resulting matrix. The fast path then computes
cosine similarity of each utterance embedding against each pain's
exemplar matrix and takes the max.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List

import numpy as np


PAIN_EXEMPLARS: Dict[str, List[str]] = {
    "pricingPain": [
        "our payroll bill keeps going up every renewal",
        "we are paying way too much for what we get",
        "the pricing does not make sense for our size",
        "your competitor quoted me a lot less",
        "i cannot justify this cost to my owner",
        "the fees they charge for extras are crazy",
        "i got hit with a year end surcharge i did not expect",
        "we are trying to cut costs this year",
        "budget is really tight right now",
        "the per employee fee is eating us alive",
        "i feel like i am being nickel and dimed",
        "they raised the price again this year",
        "we need something more affordable",
        "can you sharpen the pencil on the price",
        "our margins cannot absorb another increase",
        "we are shopping around for a better rate",
        "i am paying for stuff i do not even use",
        "the quote i got from you guys was a lot cheaper",
        "honestly the cost is the main reason we are looking",
        "i looked at my invoice and i was shocked",
        "there are too many add on fees",
        "i want to know the all in price",
        "it is just way out of budget for us",
        "we cannot afford to keep paying them this much",
        "price is the number one issue for me",
    ],
    "servicePain": [
        "nobody ever picks up the phone when i call them",
        "my rep leaves the company every six months",
        "i send emails and nobody responds for days",
        "last time they made a mistake on our taxes",
        "they filed our 941 wrong and it took weeks to fix",
        "the support has gone downhill since they got bought",
        "you can never reach a human over there",
        "i get passed around three different people every call",
        "they messed up a direct deposit and employees were pissed",
        "my payroll specialist changed again this quarter",
        "i basically have no dedicated contact",
        "they do not call me back",
        "service has been terrible lately",
        "i waited on hold for over an hour last week",
        "their help desk has no idea what they are doing",
        "we keep having the same problem over and over",
        "i am tired of fixing their mistakes",
        "every time there is an issue i have to escalate it myself",
        "nobody takes ownership when something goes wrong",
        "i do not feel like they care about us as a client",
        "the response time is unacceptable",
        "i get a different answer every time i call",
        "my last two paychecks went out late because of them",
        "the account manager is completely unreachable",
        "honestly we are fed up with their service",
    ],
    "manualProcessPain": [
        "i still do payroll in a spreadsheet every week",
        "my team spends hours keying in hours from paper timesheets",
        "it takes me a whole day to run payroll",
        "we are doing everything by hand right now",
        "onboarding a new hire is like a four hour project",
        "i have to copy the same info into three systems",
        "we are drowning in paperwork",
        "every new employee means i am manually filling out i9 and w4",
        "i track pto in an excel sheet and it is a mess",
        "managers hand me paper timesheets every friday",
        "i rekey numbers from the time clock into the payroll system",
        "it is all duplicate data entry for me",
        "my bookkeeper spends half her week on payroll admin",
        "we still cut paper checks because nothing is integrated",
        "payroll day completely eats up my monday",
        "there is no automation at all right now",
        "i have to chase people down for their hours",
        "i literally print out reports and type them into quickbooks",
        "we have zero visibility into labor cost until i run the numbers",
        "this is all so manual i cannot scale it",
        "i spend more time on payroll than on actual business",
        "everything is tracked on paper",
        "updating benefits elections is a nightmare of forms",
        "tip reporting is a manual spreadsheet exercise",
        "it is just a ton of admin work every pay period",
    ],
    "compliancePain": [
        "i am scared we are going to fail an audit",
        "i do not know if we are compliant with the new labor law",
        "we got a notice from the irs last year",
        "i am worried about aca reporting this year",
        "the state just changed paid leave rules and i am lost",
        "we had a wage and hour complaint last quarter",
        "i do not have time to track all these regulations",
        "we might be misclassifying some of our contractors",
        "i have no idea how to handle multi state tax filings",
        "cobra notices are something i constantly miss",
        "we are behind on our eeo reporting",
        "osha stuff is a huge concern in our industry",
        "hipaa compliance is a nightmare for us",
        "i am afraid of getting hit with a penalty",
        "i do not know if our handbook is up to date with the law",
        "we are about to cross fifty employees and the rules change",
        "payroll tax notices just keep showing up",
        "i am not confident we are filing 1099s correctly",
        "workers comp audit time is terrifying every year",
        "the new pay transparency law has us scrambling",
        "i need help staying on top of compliance",
        "we got dinged on our last audit and i want to fix it",
        "overtime rules in our state are confusing",
        "we do not have an hr person to catch this stuff",
        "compliance risk is keeping me up at night",
    ],
    "integrationPain": [
        "my payroll does not talk to my accounting software",
        "i have to export a file from one system and import it to another",
        "quickbooks and my payroll are completely disconnected",
        "benefits elections do not sync back to payroll",
        "my time clock does not integrate with anything",
        "our pos system does not talk to payroll",
        "i wish gusto and netsuite would just work together",
        "every system is its own silo",
        "i manually bridge four different tools",
        "we are using five different vendors and none of them connect",
        "there is no single source of truth for employee data",
        "the gl feed from payroll is always broken",
        "our 401k provider and payroll never agree on deferrals",
        "i want one system that handles everything",
        "toast and adp do not share data cleanly",
        "every integration between our tools is held together with duct tape",
        "i upload a csv every week to move data between systems",
        "the api for our current provider barely works",
        "new hire info has to be entered in five different places",
        "we cannot get our scheduling software to sync with payroll",
        "reporting is impossible because the systems are not connected",
        "i need an integrated hris",
        "everything is on a separate platform right now",
        "the handoff between hr and payroll is totally manual",
        "integration is the biggest pain we have today",
    ],
}


PAIN_TYPES: List[str] = list(PAIN_EXEMPLARS.keys())


# ============================================================
# Embedding cache
# ============================================================

class ExemplarEmbeddings:
    """Holds per-pain-type exemplar embedding matrices for fast cosine sim."""

    def __init__(self, matrices: Dict[str, np.ndarray]):
        self.matrices = matrices  # pain_type -> (N, D) float32, L2-normalized

    def pain_types(self) -> List[str]:
        return list(self.matrices.keys())

    def best_similarity(self, utt_emb: np.ndarray, pain_type: str) -> float:
        mat = self.matrices.get(pain_type)
        if mat is None or mat.size == 0:
            return 0.0
        # utt_emb is L2-normalized (1, D); matrix is (N, D) L2-normalized.
        sims = mat @ utt_emb
        return float(np.max(sims))


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (mat / norms).astype(np.float32)


@lru_cache(maxsize=1)
def load_exemplar_embeddings(model_name: str = "text-embedding-3-small") -> ExemplarEmbeddings:
    """
    Compute (or reuse) embeddings for all exemplar phrases. Cached per process.

    Uses langchain_openai.OpenAIEmbeddings so it matches the RAG pipeline.
    Falls back to a zero-matrix if the embedder is not available - the
    fast path should still work on lexical scoring alone.
    """
    try:
        from langchain_openai import OpenAIEmbeddings  # type: ignore
    except Exception as err:  # pragma: no cover - optional path
        print(f"[pain_exemplars] OpenAIEmbeddings unavailable: {err}. Semantic scoring disabled.")
        return ExemplarEmbeddings(matrices={pt: np.zeros((0, 1), dtype=np.float32) for pt in PAIN_TYPES})

    embedder = OpenAIEmbeddings(model=model_name)
    matrices: Dict[str, np.ndarray] = {}
    for pain_type, phrases in PAIN_EXEMPLARS.items():
        if not phrases:
            matrices[pain_type] = np.zeros((0, 1), dtype=np.float32)
            continue
        vectors = embedder.embed_documents(phrases)
        mat = np.asarray(vectors, dtype=np.float32)
        matrices[pain_type] = _l2_normalize(mat)

    total = sum(m.shape[0] for m in matrices.values())
    print(f"[pain_exemplars] Embedded {total} exemplars across {len(matrices)} pain types")
    return ExemplarEmbeddings(matrices=matrices)


def embed_utterance(text: str, model_name: str = "text-embedding-3-small") -> np.ndarray:
    """Embed a single utterance and L2-normalize. Returns (D,) float32."""
    try:
        from langchain_openai import OpenAIEmbeddings  # type: ignore
    except Exception:
        return np.zeros((1,), dtype=np.float32)

    embedder = OpenAIEmbeddings(model=model_name)
    vec = embedder.embed_query(text)
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm
