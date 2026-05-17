"""
intent_classifier/classifier.py
---------------------------------
Loads the trained intent classifier and predicts intent for any message.

Usage:
    from intent_classifier.classifier import IntentClassifier
    clf = IntentClassifier()
    result = clf.predict("don't forget to call me tomorrow")
    # {"intent": "reminder", "confidence": 0.94}
"""

import pickle, time
from pathlib import Path

MODELS_DIR      = Path(__file__).parent.parent / "models"
CLASSIFIER_PATH = MODELS_DIR / "intent_classifier.pkl"

LABELS = ["reminder", "emotional-support", "action-item", "small-talk", "unknown"]


class IntentClassifier:
    def __init__(self):
        print("[intent] Loading classifier ...")
        with open(CLASSIFIER_PATH, "rb") as f:
            self.pipeline = pickle.load(f)
        print("[intent] Ready")

    def predict(self, text: str) -> dict:
        t0 = time.perf_counter()
        probs  = self.pipeline.predict_proba([text])[0]
        intent = self.pipeline.classes_[probs.argmax()]
        conf   = float(probs.max())
        ms     = (time.perf_counter() - t0) * 1000

        return {
            "intent"     : intent,
            "confidence" : round(conf, 4),
            "latency_ms" : round(ms, 2),
            "all_scores" : {
                cls: round(float(p), 4)
                for cls, p in zip(self.pipeline.classes_, probs)
            },
        }


if __name__ == "__main__":
    clf = IntentClassifier()
    tests = [
        "don't forget to call me tomorrow",
        "I'm feeling really sad and anxious",
        "can you book a table for dinner tonight",
        "hey how are you doing today",
        "what is the speed of light",
    ]
    for t in tests:
        r = clf.predict(t)
        print(f"  [{r['intent']:18s} {r['confidence']:.2f}] {t}")