from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from app.knowledge_base import TRAVEL_DOCUMENTS


def _tokenize_bm25(text: str) -> list[str]:
    """Mixed Chinese/English tokenizer balancing exact codes, words, and Chinese bigrams."""
    text = text.lower()
    en_tokens = re.findall(r"[a-z0-9_.-]+", text)
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    zh_bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
    return en_tokens + zh_chars + zh_bigrams


def _char_ngram_vector(text: str) -> dict[str, float]:
    """Lightweight deterministic char-ngram TF vector (dense-free offline semantic proxy)."""
    cleaned = re.sub(r"\s+", "", text.lower())
    grams: list[str] = []
    for n in (2, 3):
        grams.extend(cleaned[i : i + n] for i in range(max(0, len(cleaned) - n + 1)))
    if not grams:
        grams = list(cleaned)
    counts = Counter(grams)
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {k: v / norm for k, v in counts.items()}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


@dataclass
class RetrievalHit:
    doc_id: str
    title: str
    category: str
    section: str
    version: str
    content: str
    bm25_score: float
    vector_score: float
    rrf_score: float
    rerank_score: float

    def to_citation(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "section": self.section,
            "category": self.category,
            "version": self.version,
            "snippet": self.content[:140] + ("..." if len(self.content) > 140 else ""),
            "scores": {
                "bm25": round(self.bm25_score, 4),
                "vector": round(self.vector_score, 4),
                "rrf": round(self.rrf_score, 4),
                "rerank": round(self.rerank_score, 4),
            },
        }


class HybridRAGEngine:
    """
    Production-pattern Hybrid RAG over curated static travel policies & guides:
    1. Structured domain documents with metadata (doc_id, category, section, version)
    2. Dual-channel recall: BM25 lexical + Vector similarity (metadata filter supported)
    3. Reciprocal Rank Fusion (RRF, k=60)
    4. Cross-signal Rerank (coverage + title boost + phrase overlap)
    5. Low-confidence threshold -> safe refusal / clarification to prevent hallucinations
    """

    def __init__(self, documents: list[dict] | None = None, min_confidence: float = 0.22):
        self.documents = documents or TRAVEL_DOCUMENTS
        self.min_confidence = min_confidence
        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[Counter] = []
        self._doc_vectors: list[dict[str, float]] = []
        self._df: Counter = Counter()
        self._avg_dl: float = 1.0
        self._build_index()

    def _build_index(self) -> None:
        total_len = 0
        for doc in self.documents:
            full_text = f"{doc['title']} {doc['section']} {doc['content']}"
            tokens = _tokenize_bm25(full_text)
            tf = Counter(tokens)
            self._doc_tokens.append(tokens)
            self._doc_tf.append(tf)
            self._doc_vectors.append(_char_ngram_vector(full_text))
            total_len += len(tokens)
            for term in tf:
                self._df[term] += 1
        self._avg_dl = total_len / max(1, len(self.documents))

    def _bm25_scores(self, query: str, indices: list[int], k1: float = 1.5, b: float = 0.75) -> dict[int, float]:
        q_tokens = _tokenize_bm25(query)
        n_docs = len(self.documents)
        scores: dict[int, float] = {}
        for idx in indices:
            dl = len(self._doc_tokens[idx]) or 1
            tf = self._doc_tf[idx]
            score = 0.0
            for t in q_tokens:
                if t not in tf:
                    continue
                df = self._df[t]
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                freq = tf[t]
                score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / self._avg_dl))
            scores[idx] = score
        return scores

    def _vector_scores(self, query: str, indices: list[int]) -> dict[int, float]:
        q_vec = _char_ngram_vector(query)
        return {idx: _cosine(q_vec, self._doc_vectors[idx]) for idx in indices}

    def _rerank_score(self, query: str, doc: dict, bm25: float, vec: float) -> float:
        """Cross-signal reranker combining lexical coverage, title match, and normalized scores."""
        q_terms = {t for t in _tokenize_bm25(query) if len(t) >= 2}
        title_terms = set(_tokenize_bm25(doc["title"] + " " + doc["section"]))
        content_terms = set(_tokenize_bm25(doc["content"]))

        title_cov = (len(q_terms & title_terms) / len(q_terms)) if q_terms else 0.0
        content_cov = (len(q_terms & content_terms) / len(q_terms)) if q_terms else 0.0
        bm25_norm = 1.0 - math.exp(-bm25 / 8.0) if bm25 > 0 else 0.0
        vec_norm = min(1.0, vec * 2.4)
        return round(0.32 * title_cov + 0.28 * content_cov + 0.25 * bm25_norm + 0.15 * vec_norm, 4)

    def search(self, query: str, top_k: int = 3, category: str | None = None, rrf_k: int = 60) -> dict:
        indices = [
            i for i, d in enumerate(self.documents)
            if not category or d["category"] == category
        ]
        if not indices:
            return {"status": "low_confidence", "hits": [], "reason": "未匹配到对应类别知识文档"}

        bm25_map = self._bm25_scores(query, indices)
        vec_map = self._vector_scores(query, indices)

        bm25_ranked = sorted(indices, key=lambda i: bm25_map[i], reverse=True)
        vec_ranked = sorted(indices, key=lambda i: vec_map[i], reverse=True)

        rrf_scores: dict[int, float] = defaultdict(float)
        for rank, idx in enumerate(bm25_ranked, start=1):
            if bm25_map[idx] > 0:
                rrf_scores[idx] += 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(vec_ranked, start=1):
            if vec_map[idx] > 0:
                rrf_scores[idx] += 1.0 / (rrf_k + rank)

        candidates = sorted(indices, key=lambda i: rrf_scores[i], reverse=True)[: max(top_k * 2, 5)]
        hits: list[RetrievalHit] = []
        for idx in candidates:
            doc = self.documents[idx]
            rerank = self._rerank_score(query, doc, bm25_map[idx], vec_map[idx])
            hits.append(
                RetrievalHit(
                    doc_id=doc["doc_id"],
                    title=doc["title"],
                    category=doc["category"],
                    section=doc["section"],
                    version=doc["version"],
                    content=doc["content"],
                    bm25_score=bm25_map[idx],
                    vector_score=vec_map[idx],
                    rrf_score=rrf_scores[idx],
                    rerank_score=rerank,
                )
            )

        hits.sort(key=lambda h: (h.rerank_score, h.rrf_score), reverse=True)
        top_hits = hits[:top_k]
        best = top_hits[0].rerank_score if top_hits else 0.0

        if best < self.min_confidence:
            return {
                "status": "low_confidence",
                "confidence": round(best, 4),
                "hits": [h.to_citation() for h in top_hits if h.rerank_score > 0.05],
                "reason": "知识库置信度低于安全阈值，触发澄清或安全拒答以防幻觉",
            }

        return {
            "status": "ok",
            "confidence": round(best, 4),
            "hits": [h.to_citation() for h in top_hits if h.rerank_score >= self.min_confidence * 0.6],
            "top_content": top_hits[0].content,
            "top_doc_id": top_hits[0].doc_id,
            "top_title": top_hits[0].title,
            "top_section": top_hits[0].section,
        }
