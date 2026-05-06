"""
extractor.py  —  run once
-------------------------
Extracts user persona from conversations using local Ollama (Mistral).
Saves result to models/persona.json

Prerequisites:
    ollama serve        # must be running
    ollama pull mistral

Run:
    python persona/extractor.py
"""

import json, pickle, re, sys
from pathlib import Path
from collections import defaultdict
from langchain_community.llms import Ollama

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import SAMPLE_CONVS, OLLAMA_MODEL

MODELS_DIR   = Path(__file__).parent.parent / "models"
STORE_PATH   = MODELS_DIR / "rag_store.pkl"
PERSONA_PATH = MODELS_DIR / "persona.json"


def extract_persona():
    print("[extractor] Loading store ...")
    with open(STORE_PATH, "rb") as f:
        store = pickle.load(f)

    grouped = defaultdict(list)
    for msg in store["all_messages"]:
        grouped[msg["conv_id"]].append(msg)
    conversations = [grouped[k] for k in sorted(grouped)]

    sample_text = []
    for conv in conversations[:SAMPLE_CONVS]:
        for msg in conv:
            sample_text.append(f"{msg['speaker']}: {msg['text']}")
        sample_text.append("---")

    conversation_text = "\n".join(sample_text)

    prompt = f"""You are analyzing a dataset of real conversations to extract a user persona.

Based ONLY on what is explicitly stated in these conversations, extract:
1. Habits — routines, food, hobbies, sleep
2. Personal facts — job, location, relationships, events
3. Personality traits — funny, serious, empathetic, curious, etc.
4. Communication style — message length, tone, formality, slang/emoji use

Return ONLY a valid JSON object with exactly these keys:
{{
  "habits": ["..."],
  "personal_facts": ["..."],
  "personality_traits": ["..."],
  "communication_style": {{
    "message_length": "short/medium/long",
    "tone": "...",
    "formality": "formal/informal/mixed",
    "notable_patterns": ["..."]
  }},
  "summary": "2-3 sentence description of this user"
}}

Do not guess. Only include what is evidenced in the text.

CONVERSATIONS:
{conversation_text[:6000]}
"""

    print(f"[extractor] Calling Ollama ({OLLAMA_MODEL}) — may take a minute ...")
    llm = Ollama(model=OLLAMA_MODEL)
    raw = llm.invoke(prompt).strip()

    # Extract JSON block (Mistral sometimes adds prose around it)
    if "```" in raw:
        raw = raw.split("```")[1].lstrip("json").strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        raw = match.group(0)

    persona = json.loads(raw)
    with open(PERSONA_PATH, "w") as f:
        json.dump(persona, f, indent=2)

    print(f"[extractor] Saved -> {PERSONA_PATH}")
    print(json.dumps(persona, indent=2))
    return persona


if __name__ == "__main__":
    extract_persona()