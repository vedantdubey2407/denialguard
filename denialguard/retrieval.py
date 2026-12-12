"""Hybrid retrieval: metadata filtering (payer, procedure, denial reason) + TF-IDF ranking."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .corpus import Passage, build_corpus


class PolicyRetriever:
    def __init__(self, passages: list[Passage] | None = None):
        self.passages = passages or build_corpus()
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([f"{p.title}. {p.text}" for p in self.passages])

    def search(self, query: str, payer: str | None = None, cpt: str | None = None,
               reason: str | None = None, k: int = 4) -> list[tuple[Passage, float]]:
        sims = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        scored = []
        for p, s in zip(self.passages, sims, strict=True):
            if payer and p.payer not in (None, payer):
                continue                      # never retrieve another payer's rules
            if cpt and p.cpt not in (None, cpt):
                continue
            boost = 0.0
            if reason and reason in p.topics:
                boost += 0.5                  # passage addresses this denial reason
            if payer and p.payer == payer:
                boost += 0.1
            if cpt and p.cpt == cpt:
                boost += 0.1
            scored.append((p, float(s) + boost))
        scored.sort(key=lambda t: -t[1])
        return scored[:k]
