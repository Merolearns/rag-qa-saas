"""Chunking, BM25 retrieval, and extractive answers.

Standard library only. Documents are split into overlapping chunks,
indexed with BM25 (corpus IDF), and answers are assembled from the
best-matching sentences in the top chunks - no generative model.
"""

import html
import math
import re
from collections import Counter

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
MAX_BYTES = 5 * 1024 * 1024
SCORE_THRESHOLD = 1.0
TOP_K = 5

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "once", "here", "there", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "can",
    "will", "just", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "what", "which", "who",
    "whom", "this", "that", "these", "those", "am", "it", "its", "of",
    "as", "how", "why", "where", "i", "you", "he", "she", "we", "they",
    "me", "him", "her", "us", "them", "my", "your", "his", "our", "their",
}


def tokenize(text):
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into chunks of about `size` chars, paragraph-aware.

    Paragraphs are packed together until the size limit; a paragraph
    longer than the limit is split with a sliding window so the
    overlap carries context across the cut.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks = []
    current = ""
    for para in paragraphs:
        if len(para) > size:
            if current:
                chunks.append(current)
                current = ""
            start = 0
            while start < len(para):
                chunks.append(para[start:start + size])
                if start + size >= len(para):
                    break
                start += size - overlap
            continue
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= size:
            current = candidate
        else:
            chunks.append(current)
            current = para
    if current:
        chunks.append(current)
    return chunks


def word_count(text):
    return len(text.split())


class Index:
    """BM25 index over a list of chunk dicts."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.n = len(self.chunks)
        self.doc_freq = Counter()
        self.term_freqs = []
        self.lengths = []
        total_len = 0
        for chunk in self.chunks:
            tokens = tokenize(chunk["text"])
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            self.lengths.append(len(tokens))
            total_len += len(tokens)
            for term in tf:
                self.doc_freq[term] += 1
        self.avg_len = (total_len / self.n) if self.n else 0.0

    def idf(self, term):
        df = self.doc_freq.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, query, top_k=TOP_K):
        if not self.chunks:
            return []
        terms = tokenize(query)
        if not terms:
            return []
        k1, b = 1.5, 0.75
        scored = []
        for i, chunk in enumerate(self.chunks):
            tf = self.term_freqs[i]
            dl = self.lengths[i] or 1
            score = 0.0
            for term in set(terms):
                freq = tf.get(term, 0)
                if not freq:
                    continue
                denom = freq + k1 * (1 - b + b * dl / (self.avg_len or 1))
                score += self.idf(term) * (freq * (k1 + 1)) / denom
            if score > 0:
                scored.append({**chunk, "score": round(score, 3)})
        scored.sort(key=lambda c: c["score"], reverse=True)
        return scored[:top_k]


def split_sentences(text):
    parts = _SENTENCE_RE.split(text.replace("\n", " "))
    return [p.strip() for p in parts if len(p.strip()) > 20]


def answer_question(question, chunks, top_k=TOP_K):
    """Build an extractive answer from the user's own chunks.

    Returns a dict: found, answer text, citations (list of chunk
    dicts with score and snippet). Below the score threshold the
    honest answer is that the documents do not cover the question.
    """
    index = Index(chunks)
    hits = index.search(question, top_k=top_k)
    if not hits or hits[0]["score"] < SCORE_THRESHOLD:
        return {"found": False, "answer": "", "citations": []}
    q_terms = set(tokenize(question))
    candidates = []
    for hit in hits:
        for sent in split_sentences(hit["text"]):
            overlap = len(q_terms & set(tokenize(sent)))
            if overlap:
                candidates.append((overlap, hit, sent))
    candidates.sort(key=lambda c: c[0], reverse=True)
    picked, seen, cited_ids = [], set(), []
    for _, hit, sent in candidates:
        if sent in seen:
            continue
        seen.add(sent)
        picked.append((hit, sent))
        key = (hit["document_id"], hit["chunk_index"])
        if key not in [c["key"] for c in cited_ids]:
            cited_ids.append({"key": key, "hit": hit})
        if len(picked) >= 3:
            break
    if not picked:
        picked = [(hits[0], split_sentences(hits[0]["text"])[0]
                   if split_sentences(hits[0]["text"]) else hits[0]["text"][:240])]
        cited_ids = [{"key": (hits[0]["document_id"], hits[0]["chunk_index"]), "hit": hits[0]}]
    parts = []
    for hit, sent in picked:
        parts.append(f"{sent} [{hit['document_name']} \u00a7{hit['chunk_index'] + 1}]")
    citations = []
    for entry in cited_ids:
        hit = entry["hit"]
        citations.append({
            "document_id": hit["document_id"],
            "document_name": hit["document_name"],
            "chunk_index": hit["chunk_index"],
            "score": hit["score"],
            "snippet": hit["text"][:280],
        })
    return {"found": True, "answer": " ".join(parts), "citations": citations}


def render_bar_svg(items, title="Chunks per document", width=640, height=320):
    """Server-rendered SVG bar chart. items: list of (label, value)."""
    title_e = html.escape(str(title))
    pad_l, pad_r, pad_t, pad_b = 56, 16, 36, 44
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{title_e}" '
        f'class="chart-svg" xmlns="http://www.w3.org/2000/svg">',
        f'<text x="{width / 2}" y="22" text-anchor="middle" class="chart-title">{title_e}</text>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" class="axis"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" class="axis"/>',
    ]
    values = [v for _, v in items]
    peak = max(values) if values else 0
    peak = peak or 1
    if items:
        slot = plot_w / len(items)
        bar_w = max(slot * 0.6, 2)
        for i, (label, val) in enumerate(items):
            h = (val / peak) * plot_h
            bx = pad_l + i * slot + (slot - bar_w) / 2
            by = pad_t + plot_h - h
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="#4f46e5"/>')
            parts.append(f'<text x="{bx + bar_w / 2:.1f}" y="{max(by - 5, 12):.1f}" text-anchor="middle" class="tick">{val}</text>')
            short = html.escape(str(label)[:16])
            parts.append(f'<text x="{bx + bar_w / 2:.1f}" y="{pad_t + plot_h + 16}" text-anchor="middle" class="tick">{short}</text>')
    else:
        parts.append(f'<text x="{width / 2}" y="{height / 2}" text-anchor="middle" class="tick">No documents yet</text>')
    parts.append("</svg>")
    return "".join(parts)
