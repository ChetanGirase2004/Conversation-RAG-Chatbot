"""
conflict_resolver/resolver.py
------------------------------
Part 3 (Round 2) — Conflict Resolution in RAG

When a query matches chunks from multiple topic checkpoints with
contradictory context, this resolver:
  1. Retrieves all matching chunks across ALL topic checkpoints
  2. Scores each chunk by recency + emotional weight
  3. Detects contradictions between chunks
  4. Returns a merged, coherent answer with contradictions flagged

Usage:
    from conflict_resolver.resolver import ConflictResolver
    cr = ConflictResolver(rag_retriever)
    result = cr.resolve("Did I mention anything about my sister?")
"""

import sys, re, pickle
from pathlib import Path
from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import EMBEDDING_MODEL

MODELS_DIR = Path(__file__).parent.parent / "models"
STORE_PATH = MODELS_DIR / "rag_store.pkl"

# Emotional weight keywords — higher = more emotionally significant
EMOTIONAL_KEYWORDS = [
    "love", "hate", "miss", "died", "death", "cancer", "broke up", "married",
    "pregnant", "lost", "scared", "afraid", "excited", "devastated", "heartbroken",
    "fired", "promoted", "accident", "hospital", "surgery", "sister", "brother",
    "mom", "dad", "friend", "boyfriend", "girlfriend",
]

# Contradiction signal pairs — if chunk A has word1 and chunk B has word2, flag
CONTRADICTION_PAIRS = [
    ("love",    "hate"),
    ("alive",   "died"),
    ("together","broke up"),
    ("happy",   "sad"),
    ("close",   "estranged"),
    ("talk",    "not speaking"),
    ("married", "divorced"),
    ("healthy", "sick"),
    ("good",    "bad"),
    ("yes",     "no"),
    ("does",    "doesn't"),
    ("has",     "doesn't have"),
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def emotional_weight(text: str) -> float:
    """Score 0.0–1.0 based on presence of emotionally significant words."""
    text_lower = text.lower()
    hits = sum(1 for kw in EMOTIONAL_KEYWORDS if kw in text_lower)
    return min(hits / 5.0, 1.0)   # cap at 1.0


def recency_score(global_index: int, total_messages: int) -> float:
    """More recent messages score higher (0.0 = oldest, 1.0 = newest)."""
    return global_index / max(total_messages, 1)


def detect_contradictions(chunks: list) -> list:
    """
    Compare all chunk pairs for contradicting signals.
    Returns list of (chunk_i_idx, chunk_j_idx, reason) tuples.
    """
    contradictions = []
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            text_i = chunks[i]["text"].lower()
            text_j = chunks[j]["text"].lower()
            for word1, word2 in CONTRADICTION_PAIRS:
                if word1 in text_i and word2 in text_j:
                    contradictions.append((i, j, f'"{word1}" vs "{word2}"'))
                    break
                if word2 in text_i and word1 in text_j:
                    contradictions.append((i, j, f'"{word2}" vs "{word1}"'))
                    break
    return contradictions


class ConflictResolver:
    def __init__(self, retriever=None):
        print("[resolver] Loading store ...")
        with open(STORE_PATH, "rb") as f:
            self.store = pickle.load(f)

        self.all_messages    = self.store["all_messages"]
        self.topic_chkpts    = self.store["topic_checkpoints"]
        self.total_messages  = len(self.all_messages)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[resolver] Loading embedding model on {device} ...")
        self.model  = SentenceTransformer(EMBEDDING_MODEL, device=device)
        self.device = device
        print("[resolver] Ready")

    def _embed(self, text: str) -> np.ndarray:
        return self.model.encode(
            [text], normalize_embeddings=True, device=self.device
        ).astype("float32")

    def resolve(self, query: str, top_n: int = 12) -> dict:
        """
        Full conflict-aware retrieval pipeline:
        1. Search across ALL topic checkpoints
        2. Score each matched message by recency + emotional weight
        3. Detect contradictions
        4. Return ranked chunks + merged coherent answer
        """
        q_emb = self._embed(query)

        # ── Step 1: broad search across all messages ──────────────────────────
        # Embed all messages and find matches (chunked to avoid OOM)
        matched = []
        CHUNK = 2000
        all_embs = []

        for start in range(0, len(self.all_messages), CHUNK):
            batch = self.all_messages[start:start+CHUNK]
            embs  = self.model.encode(
                [m["text"] for m in batch],
                normalize_embeddings=True,
                device=self.device,
                show_progress_bar=False,
            ).astype("float32")
            sims = cosine_similarity(q_emb, embs)[0]
            for i, (msg, sim) in enumerate(zip(batch, sims)):
                if sim > 0.25:   # relevance threshold
                    matched.append({**msg, "sim": float(sim)})

        if not matched:
            return {
                "answer"         : "No relevant mentions found in the conversations.",
                "chunks"         : [],
                "contradictions" : [],
                "warning"        : None,
            }

        # ── Step 2: score by recency + emotional weight ───────────────────────
        for m in matched:
            rec   = recency_score(m["global_index"], self.total_messages)
            emo   = emotional_weight(m["text"])
            # Combined score: similarity (50%) + recency (30%) + emotion (20%)
            m["final_score"] = 0.5 * m["sim"] + 0.3 * rec + 0.2 * emo

        # Sort and take top N
        matched.sort(key=lambda x: x["final_score"], reverse=True)
        top_chunks = matched[:top_n]

        # ── Step 3: detect which topic checkpoint each chunk belongs to ───────
        checkpoint_groups = defaultdict(list)
        for chunk in top_chunks:
            gidx = chunk["global_index"]
            for cp_idx, cp in enumerate(self.topic_chkpts):
                if cp["start"] <= gidx <= cp["end"]:
                    checkpoint_groups[cp_idx].append(chunk)
                    break

        # ── Step 4: contradiction detection ──────────────────────────────────
        contradictions = detect_contradictions(top_chunks)
        has_contradiction = len(contradictions) > 0

        # ── Step 5: build merged answer ───────────────────────────────────────
        answer_lines = []
        answer_lines.append(f"Found {len(top_chunks)} relevant mentions across {len(checkpoint_groups)} topic segments.\n")

        for cp_idx in sorted(checkpoint_groups.keys()):
            cp     = self.topic_chkpts[cp_idx]
            chunks = checkpoint_groups[cp_idx]
            answer_lines.append(f"[Topic segment {cp_idx+1} | messages {cp['start']}–{cp['end']}]")
            for c in chunks[:3]:   # max 3 per segment
                answer_lines.append(f"  • {c['speaker']}: {c['text'][:150]}")
                answer_lines.append(f"    (recency={recency_score(c['global_index'], self.total_messages):.2f}, "
                                    f"emotion={emotional_weight(c['text']):.2f}, "
                                    f"score={c['final_score']:.3f})")
            answer_lines.append("")

        if has_contradiction:
            answer_lines.append("⚠️  CONTRADICTIONS DETECTED:")
            for i, j, reason in contradictions[:5]:
                answer_lines.append(
                    f"  Chunk {i+1} vs Chunk {j+1}: {reason}\n"
                    f"    '{top_chunks[i]['text'][:80]}'\n"
                    f"    vs '{top_chunks[j]['text'][:80]}'"
                )

        return {
            "answer"              : "\n".join(answer_lines),
            "chunks"              : top_chunks,
            "contradictions"      : contradictions,
            "checkpoint_groups"   : dict(checkpoint_groups),
            "warning"             : "Contradictory context detected across topic segments." if has_contradiction else None,
        }


if __name__ == "__main__":
    cr = ConflictResolver()
    result = cr.resolve("Did I mention anything about my sister?")
    print(result["answer"])
    if result["warning"]:
        print(f"\nWARNING: {result['warning']}")