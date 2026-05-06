"""
train_rag.py  —  run once
-------------------------
1. Embeds every message with sentence-transformers (CUDA if available)
2. Detects topic changes via cosine similarity → topic checkpoints + summaries
3. Creates 100-message rolling checkpoints
4. Builds a FAISS index
5. Saves ONLY what's expensive to recompute:
      models/faiss.index   — the vector index
      models/rag_store.pkl — messages + checkpoint summaries

All tunable settings live in config.py — nothing is saved as "parameters".
"""

import sys, pickle, time
import numpy as np
import torch
import faiss
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import EMBEDDING_MODEL, TOPIC_THRESHOLD, CHECKPOINT_EVERY, BATCH_SIZE
from rag.parser import parse_csv

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)
FAISS_PATH = MODELS_DIR / "faiss.index"
STORE_PATH = MODELS_DIR / "rag_store.pkl"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[train] Device: {DEVICE}")


def embed_texts(model, texts):
    return model.encode(
        texts,
        batch_size=BATCH_SIZE,
        device=DEVICE,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).astype("float32")


def summarise(messages):
    """Fast offline summary — first 15 messages joined, capped at 400 chars."""
    joined = " | ".join(f"{m['speaker']}: {m['text']}" for m in messages[:15])
    return joined[:400]


def train():
    t0 = time.time()

    conversations, all_messages = parse_csv()

    print(f"[train] Loading '{EMBEDDING_MODEL}' ...")
    model = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)

    print(f"[train] Embedding {len(all_messages)} messages ...")
    all_embeddings = embed_texts(model, [m["text"] for m in all_messages])

    # Topic checkpoints
    print("[train] Detecting topic checkpoints ...")
    topic_checkpoints = []
    seg_start = 0
    seg_msgs  = [all_messages[0]]
    prev_emb  = all_embeddings[0:1]

    for i in tqdm(range(1, len(all_messages)), desc="Topic detection"):
        sim = cosine_similarity(prev_emb, all_embeddings[i:i+1])[0][0]
        if sim < TOPIC_THRESHOLD:
            topic_checkpoints.append({
                "start"    : seg_start,
                "end"      : i - 1,
                "summary"  : summarise(seg_msgs),
                "embedding": all_embeddings[seg_start:i].mean(axis=0),
            })
            seg_start = i
            seg_msgs  = []
        seg_msgs.append(all_messages[i])
        prev_emb = all_embeddings[i:i+1]

    topic_checkpoints.append({
        "start"    : seg_start,
        "end"      : len(all_messages) - 1,
        "summary"  : summarise(seg_msgs),
        "embedding": all_embeddings[seg_start:].mean(axis=0),
    })

    # Rolling checkpoints
    print("[train] Creating rolling checkpoints ...")
    rolling_checkpoints = []
    for start in range(0, len(all_messages), CHECKPOINT_EVERY):
        end = min(start + CHECKPOINT_EVERY, len(all_messages))
        rolling_checkpoints.append({
            "start"    : start,
            "end"      : end - 1,
            "summary"  : summarise(all_messages[start:end]),
            "embedding": all_embeddings[start:end].mean(axis=0),
        })

    # FAISS index
    print("[train] Building FAISS index ...")
    index = faiss.IndexFlatIP(all_embeddings.shape[1])
    index.add(all_embeddings)
    faiss.write_index(index, str(FAISS_PATH))

    # Save only data, not config
    store = {
        "all_messages"         : all_messages,
        "topic_checkpoints"    : topic_checkpoints,
        "rolling_checkpoints"  : rolling_checkpoints,
        "num_messages"         : len(all_messages),
    }
    with open(STORE_PATH, "wb") as f:
        pickle.dump(store, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"\n[train] Done in {time.time()-t0:.1f}s")
    print(f"  Messages           : {len(all_messages)}")
    print(f"  Topic checkpoints  : {len(topic_checkpoints)}")
    print(f"  Rolling checkpoints: {len(rolling_checkpoints)}")


if __name__ == "__main__":
    train()