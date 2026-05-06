"""
retriever.py
------------
Loads the FAISS index + rag_store.pkl and retrieves context for a query.
All settings come from config.py — nothing read from the pkl as "parameters".
"""

import pickle, sys
import numpy as np
import torch
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import EMBEDDING_MODEL, TOP_K_MSGS, TOP_K_TOPICS, TOP_K_ROLLING

MODELS_DIR = Path(__file__).parent.parent / "models"
FAISS_PATH = MODELS_DIR / "faiss.index"
STORE_PATH = MODELS_DIR / "rag_store.pkl"


class RAGRetriever:
    def __init__(self):
        print("[retriever] Loading store ...")
        with open(STORE_PATH, "rb") as f:
            self.store = pickle.load(f)

        self.all_messages   = self.store["all_messages"]
        self.topic_chkpts   = self.store["topic_checkpoints"]
        self.rolling_chkpts = self.store["rolling_checkpoints"]

        self.topic_embs   = np.stack([c["embedding"] for c in self.topic_chkpts]).astype("float32")
        self.rolling_embs = np.stack([c["embedding"] for c in self.rolling_chkpts]).astype("float32")

        print("[retriever] Loading FAISS index ...")
        self.index = faiss.read_index(str(FAISS_PATH))

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[retriever] Loading embedding model on {device} ...")
        self.model = SentenceTransformer(EMBEDDING_MODEL, device=device)
        self.device = device
        print("[retriever] Ready")

    def _embed(self, query: str) -> np.ndarray:
        return self.model.encode(
            [query],
            device=self.device,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

    def _top_k(self, q_emb, matrix, k):
        scores = (matrix @ q_emb.T).flatten()
        return np.argsort(scores)[::-1][:min(k, len(scores))].tolist()

    def retrieve(self, query: str) -> dict:
        q_emb = self._embed(query)

        # Raw message chunks via FAISS
        _, indices = self.index.search(q_emb, TOP_K_MSGS)
        msg_chunks = [
            f"{self.all_messages[i]['speaker']}: {self.all_messages[i]['text']}"
            for i in indices[0] if 0 <= i < len(self.all_messages)
        ]

        # Topic summaries
        topic_summaries = [
            self.topic_chkpts[i]["summary"]
            for i in self._top_k(q_emb, self.topic_embs, TOP_K_TOPICS)
        ]

        # Rolling summaries
        rolling_summaries = [
            self.rolling_chkpts[i]["summary"]
            for i in self._top_k(q_emb, self.rolling_embs, TOP_K_ROLLING)
        ]

        combined = "\n".join([
            "=== Topic Summaries ===",
            *[f"* {s}" for s in topic_summaries],
            "\n=== Rolling Summaries ===",
            *[f"* {s}" for s in rolling_summaries],
            "\n=== Message Chunks ===",
            *[f"  {c}" for c in msg_chunks],
        ])

        return {
            "message_chunks"    : msg_chunks,
            "topic_summaries"   : topic_summaries,
            "rolling_summaries" : rolling_summaries,
            "combined_context"  : combined,
        }