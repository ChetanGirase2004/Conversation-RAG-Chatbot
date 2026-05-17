"""
intent_classifier/train_classifier.py
--------------------------------------
Part 2 (Round 2) — Offline Intent Classifier

Trains a lightweight TF-IDF + Logistic Regression classifier.
- Model size: ~1-3 MB (well under 50MB)
- Inference: <5ms on CPU (well under 200ms)
- No OpenAI/Gemini API calls
- Fully offline

Labels: reminder / emotional-support / action-item / small-talk / unknown

Run once:
    python intent_classifier/train_classifier.py
"""

import sys, json, pickle, time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)
CLASSIFIER_PATH = MODELS_DIR / "intent_classifier.pkl"

# ── Training data (hand-crafted + pattern-based, no API needed) ───────────────
# Each entry: (text, label)
# Label set: reminder / emotional-support / action-item / small-talk / unknown

TRAINING_DATA = [
    # ── reminder ──────────────────────────────────────────────────────────────
    ("don't forget to call me tomorrow", "reminder"),
    ("remind me to take my medication", "reminder"),
    ("can you remind me about the meeting", "reminder"),
    ("don't let me forget to buy groceries", "reminder"),
    ("remember to send that email later", "reminder"),
    ("set a reminder for 6pm", "reminder"),
    ("don't forget we have plans on Friday", "reminder"),
    ("I need to remember to pay rent", "reminder"),
    ("can you remind me to water the plants", "reminder"),
    ("remind me to call the doctor", "reminder"),
    ("note to self: pick up dry cleaning", "reminder"),
    ("don't forget about mom's birthday", "reminder"),
    ("I keep forgetting to reply to that message", "reminder"),
    ("help me remember to submit the form", "reminder"),
    ("alarm for 7am tomorrow please", "reminder"),

    # ── emotional-support ─────────────────────────────────────────────────────
    ("I'm feeling really sad today", "emotional-support"),
    ("I don't know what to do I'm so stressed", "emotional-support"),
    ("I feel like nobody understands me", "emotional-support"),
    ("I'm going through a really tough time", "emotional-support"),
    ("I cried all night I miss them so much", "emotional-support"),
    ("I'm scared about the diagnosis", "emotional-support"),
    ("I feel so alone right now", "emotional-support"),
    ("everything feels hopeless lately", "emotional-support"),
    ("I had a panic attack this morning", "emotional-support"),
    ("I'm really anxious about tomorrow", "emotional-support"),
    ("my heart is broken I don't know how to move on", "emotional-support"),
    ("I feel so overwhelmed with everything", "emotional-support"),
    ("I'm not doing well mentally", "emotional-support"),
    ("I lost my dog and I'm devastated", "emotional-support"),
    ("I feel like a failure", "emotional-support"),
    ("I need someone to talk to", "emotional-support"),
    ("I'm really worried about my mom's health", "emotional-support"),
    ("I feel so exhausted and burnt out", "emotional-support"),

    # ── action-item ───────────────────────────────────────────────────────────
    ("can you book a table for two tonight", "action-item"),
    ("please send me the report by Friday", "action-item"),
    ("I need you to fix this bug", "action-item"),
    ("can you draft an email for me", "action-item"),
    ("order pizza for delivery at 7pm", "action-item"),
    ("schedule a meeting with the team", "action-item"),
    ("find me a good hotel in Paris", "action-item"),
    ("write a summary of this document", "action-item"),
    ("translate this to Spanish", "action-item"),
    ("can you search for flights to Mumbai", "action-item"),
    ("make a list of things I need to buy", "action-item"),
    ("help me write a cover letter", "action-item"),
    ("can you edit this paragraph", "action-item"),
    ("I need a recipe for pasta carbonara", "action-item"),
    ("calculate the total for these expenses", "action-item"),
    ("create a workout plan for me", "action-item"),
    ("look up the nearest pharmacy", "action-item"),

    # ── small-talk ────────────────────────────────────────────────────────────
    ("hey how are you doing today", "small-talk"),
    ("what's up", "small-talk"),
    ("good morning how did you sleep", "small-talk"),
    ("I had the best coffee this morning", "small-talk"),
    ("the weather is so nice today", "small-talk"),
    ("did you watch the game last night", "small-talk"),
    ("I love weekends so much", "small-talk"),
    ("haha that's so funny", "small-talk"),
    ("I'm just chilling at home", "small-talk"),
    ("what do you think about pineapple on pizza", "small-talk"),
    ("nice to meet you", "small-talk"),
    ("how was your day", "small-talk"),
    ("I'm bored what should I do", "small-talk"),
    ("tell me something interesting", "small-talk"),
    ("do you prefer cats or dogs", "small-talk"),
    ("I just watched a great movie", "small-talk"),
    ("it's so cold outside today", "small-talk"),
    ("I can't believe it's already December", "small-talk"),

    # ── unknown ───────────────────────────────────────────────────────────────
    ("xkcd 1234", "unknown"),
    ("asdfghjkl", "unknown"),
    ("what is the square root of 144", "unknown"),
    ("define photosynthesis", "unknown"),
    ("who won the 2022 world cup", "unknown"),
    ("the capital of France is Paris", "unknown"),
    ("print hello world in python", "unknown"),
    ("what year was Einstein born", "unknown"),
    ("how many planets are in the solar system", "unknown"),
    ("convert 100 dollars to euros", "unknown"),
    ("what is the speed of light", "unknown"),
    ("explain quantum entanglement", "unknown"),
]

# ── Augmentation: slight variations ──────────────────────────────────────────
AUGMENTED = []
for text, label in TRAINING_DATA:
    AUGMENTED.append((text, label))
    AUGMENTED.append((text.upper(), label))
    AUGMENTED.append((text + ".", label))
    AUGMENTED.append(("hey " + text, label))

ALL_DATA = TRAINING_DATA + AUGMENTED


def train():
    print(f"[classifier] Training on {len(ALL_DATA)} samples ...")

    texts  = [x[0] for x in ALL_DATA]
    labels = [x[1] for x in ALL_DATA]

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.15, random_state=42, stratify=labels
    )

    # TF-IDF + Logistic Regression pipeline
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 3),      # unigrams, bigrams, trigrams
            max_features=8000,
            sublinear_tf=True,
            min_df=1,
        )),
        ("clf", LogisticRegression(
            C=2.0,
            max_iter=1000,
            solver="lbfgs",
            multi_class="multinomial",
        )),
    ])

    pipeline.fit(X_train, y_train)

    # Evaluation
    y_pred = pipeline.predict(X_test)
    print("\n[classifier] Evaluation on held-out test set:")
    print(classification_report(y_test, y_pred))

    # Speed test
    t0 = time.perf_counter()
    for _ in range(100):
        pipeline.predict(["I'm feeling really sad can you help me"])
    elapsed_ms = (time.perf_counter() - t0) / 100 * 1000
    print(f"[classifier] Avg inference time: {elapsed_ms:.2f}ms (target: <200ms)")

    # Save
    with open(CLASSIFIER_PATH, "wb") as f:
        pickle.dump(pipeline, f, protocol=pickle.HIGHEST_PROTOCOL)

    import os
    size_mb = os.path.getsize(CLASSIFIER_PATH) / 1024 / 1024
    print(f"[classifier] Saved -> {CLASSIFIER_PATH}  ({size_mb:.2f} MB, target: <50MB)")

    return pipeline


if __name__ == "__main__":
    train()