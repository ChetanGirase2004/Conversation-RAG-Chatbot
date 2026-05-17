"""
persona_drift/detector.py
--------------------------
Adaptive Persona Engine — Part 1 (Round 2)

Tracks how the user's mood and tone changes across conversation days.
Uses Round 1's persona JSON as the baseline.

Output: models/drift_timeline.json
  [
    {
      "day": 1,
      "conv_ids": [0, 1, 2],
      "mood": "curious",
      "tone": "formal",
      "trigger": "topic:moving to a new city",
      "trigger_type": "topic",
      "evidence": "User 1: I'm excited to be moving..."
    },
    ...
  ]

Run:
    python persona_drift/detector.py
"""

import sys, json, pickle, re
from pathlib import Path
from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import EMBEDDING_MODEL

MODELS_DIR    = Path(__file__).parent.parent / "models"
STORE_PATH    = MODELS_DIR / "rag_store.pkl"
PERSONA_PATH  = MODELS_DIR / "persona.json"
DRIFT_PATH    = MODELS_DIR / "drift_timeline.json"

# Mood/tone lexicons — lightweight, no model needed
MOOD_LEXICON = {
    "curious"    : ["wonder", "curious", "interesting", "tell me", "how does", "why", "what if", "learn", "explore"],
    "frustrated" : ["ugh", "annoying", "frustrated", "tired of", "can't believe", "hate", "worst", "stressed", "exhausted"],
    "playful"    : ["haha", "lol", "joke", "funny", "silly", "fun", "laugh", "hilarious", "hehe", "lmao"],
    "casual"     : ["yeah", "yep", "cool", "awesome", "hey", "gonna", "wanna", "kinda", "sorta", "chill"],
    "formal"     : ["however", "therefore", "furthermore", "consequently", "appreciate", "regarding", "indeed", "certainly"],
    "emotional"  : ["feel", "heart", "sad", "happy", "love", "miss", "cry", "scared", "anxious", "worried", "excited"],
    "reflective" : ["think", "realize", "remember", "used to", "looking back", "i've been", "lately", "changed"],
}

TRIGGER_PATTERNS = {
    "topic"  : r"(moving|new job|breakup|exam|death|accident|travel|school|college|relationship|surgery|diagnosis)",
    "person" : r"(my (sister|brother|mom|dad|friend|boyfriend|girlfriend|partner|boss|teacher|dog|cat))",
    "event"  : r"(yesterday|last (week|night|month)|today|just happened|recently|just found out)",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def score_mood(text: str) -> dict:
    """Score each mood category by keyword hits — returns dict of mood→score."""
    text_lower = text.lower()
    scores = {}
    for mood, keywords in MOOD_LEXICON.items():
        scores[mood] = sum(1 for kw in keywords if kw in text_lower)
    return scores


def dominant_mood(scores: dict) -> tuple:
    """Return (primary_mood, secondary_mood) from scores."""
    sorted_moods = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    primary   = sorted_moods[0][0] if sorted_moods[0][1] > 0 else "neutral"
    secondary = sorted_moods[1][0] if len(sorted_moods) > 1 and sorted_moods[1][1] > 0 else None
    return primary, secondary


def detect_trigger(text: str) -> tuple:
    """Returns (trigger_type, trigger_phrase) or ('unknown', None)."""
    for trigger_type, pattern in TRIGGER_PATTERNS.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return trigger_type, match.group(0)
    return "unknown", None


def get_evidence(messages: list, mood: str) -> str:
    """Find the message that best evidences the detected mood."""
    keywords = MOOD_LEXICON.get(mood, [])
    for msg in messages:
        for kw in keywords:
            if kw in msg["text"].lower():
                return f"{msg['speaker']}: {msg['text'][:120]}"
    # fallback: first message
    return f"{messages[0]['speaker']}: {messages[0]['text'][:120]}" if messages else ""


def build_drift_timeline():
    print("[drift] Loading store and persona ...")
    with open(STORE_PATH, "rb") as f:
        store = pickle.load(f)
    with open(PERSONA_PATH) as f:
        baseline_persona = json.load(f)

    all_messages = store["all_messages"]

    # Group messages by conv_id (each conv = one "day" / session)
    grouped = defaultdict(list)
    for msg in all_messages:
        grouped[msg["conv_id"]].append(msg)

    # Load embedding model for semantic drift measurement
    print(f"[drift] Loading embedding model on {DEVICE} ...")
    model = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)

    # Baseline embedding from persona summary
    baseline_text = baseline_persona.get("summary", "neutral casual user")
    baseline_emb  = model.encode([baseline_text], normalize_embeddings=True)[0]

    timeline     = []
    prev_mood    = None
    DAY_SAMPLE   = min(500, len(grouped))   # process up to 500 conversations

    print(f"[drift] Analysing {DAY_SAMPLE} conversations ...")
    for day_num, conv_id in enumerate(sorted(grouped.keys())[:DAY_SAMPLE], start=1):
        messages = grouped[conv_id]

        # Only User 1 messages for persona drift (User 1 = the persona user)
        user_msgs = [m for m in messages if "User 1" in m["speaker"]]
        if not user_msgs:
            continue

        full_text = " ".join(m["text"] for m in user_msgs)

        # Mood scoring
        mood_scores       = score_mood(full_text)
        mood, tone        = dominant_mood(mood_scores)
        trigger_type, trigger_phrase = detect_trigger(full_text)

        # Semantic drift from baseline
        day_emb   = model.encode([full_text[:512]], normalize_embeddings=True)[0]
        drift_score = float(1 - cosine_similarity([baseline_emb], [day_emb])[0][0])

        # Only record if mood changed from previous day
        mood_changed = (mood != prev_mood)
        prev_mood    = mood

        entry = {
            "day"           : day_num,
            "conv_id"       : conv_id,
            "mood"          : mood,
            "tone"          : tone if tone else "neutral",
            "drift_score"   : round(drift_score, 4),
            "mood_changed"  : mood_changed,
            "trigger_type"  : trigger_type,
            "trigger"       : f"{trigger_type}:{trigger_phrase}" if trigger_phrase else "none",
            "evidence"      : get_evidence(user_msgs, mood),
            "message_count" : len(user_msgs),
        }
        timeline.append(entry)

    # Save
    with open(DRIFT_PATH, "w") as f:
        json.dump(timeline, f, indent=2)

    print(f"[drift] Timeline saved -> {DRIFT_PATH}")
    print(f"[drift] {len(timeline)} days analysed")

    # Print summary
    print("\n--- Drift Timeline Sample ---")
    for entry in timeline[:10]:
        changed = " [DRIFT]" if entry["mood_changed"] else ""
        print(f"  Day {entry['day']:3d} | {entry['mood']:12s} / {entry['tone']:10s} | trigger: {entry['trigger']}{changed}")

    return timeline


if __name__ == "__main__":
    build_drift_timeline()