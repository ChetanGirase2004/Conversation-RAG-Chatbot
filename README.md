# Conversation RAG Chatbot

A fully local RAG (Retrieval-Augmented Generation) system built on 11,000 real conversations.
Uses FAISS vector search + topic checkpoints + user persona extraction to answer questions about a user — powered by local Ollama Mistral (no API key needed).

> **Architecture & Sync Design** — See [`SYSTEM_DESIGN.md`](./SYSTEM_DESIGN.md) for the full system architecture, what stays local vs. syncs to cloud, conflict resolution strategy, and storage breakdown.

---

## Setup

```bash
# 1. Install Ollama
#    Mac/Linux:
curl -fsSL https://ollama.com/install.sh | sh
#    Windows: download from https://ollama.com/download

# 2. Pull Mistral model (one-time, ~4 GB)
ollama pull mistral

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Place the dataset
mkdir data
cp /path/to/conversations.csv data/
```

## Training & Run Order

### Core RAG (Run Once)

```bash
# Terminal 1 — always keep running
ollama serve

# Terminal 2
python rag/train_rag.py        # builds FAISS index + checkpoints
python persona/extractor.py    # extracts persona JSON
```

Training takes ~5-15 min on CPU, ~1-3 min on GPU.

### Round 2 — New Steps 

```bash
# Terminal 1 — always keep running
ollama serve

# Terminal 2 — Round 2 new steps only
python intent_classifier/train_classifier.py   # trains in seconds, saves 2MB model
python persona_drift/detector.py               # builds drift_timeline.json

python app.py   # → http://localhost:5000
```
## Project Structure

```
project/
├── data/
│   └── conversations.csv
├── rag/
│   ├── parser.py              # CSV → message dicts
│   ├── train_rag.py           # embed + topic/rolling checkpoints + FAISS
│   └── retriever.py           # load index + retrieve context
├── persona/
│   └── extractor.py           # Mistral-based persona extraction
├── persona_drift/             # Round 2
│   ├── __init__.py
│   └── detector.py            # builds drift_timeline.json
├── intent_classifier/         # Round 2
│   ├── __init__.py
│   ├── train_classifier.py    # trains TF-IDF + LR model (~2MB)
│   └── classifier.py
├── conflict_resolver/         # Round 2
│   ├── __init__.py
│   └── resolver.py
├── models/                    # generated after training
│   ├── faiss.index
│   ├── rag_store.pkl
│   ├── intent_classifier.pkl
│   ├── persona.json
│   └── drift_timeline.json
├── system_design/
│   └── SYSTEM_DESIGN.md       # architecture, sync & conflict resolution details
├── config.py                  # all settings in one place
├── app.py                     # Flask chatbot (use instead of main.py from Round 2)
└── requirements.txt
```

## Tech Stack
- `sentence-transformers` — message embeddings
- `faiss-cpu` — vector similarity search
- `Ollama + Mistral` — local LLM inference (fully offline)
- `LangChain` — Ollama integration
- `Flask` — chatbot web server

## Demo Video
https://drive.google.com/file/d/1hKCVr-hnR1c4y6itbQ8CRYgI0bDOk5H3/view?usp=sharing
https://drive.google.com/file/d/1niB7Swdv5aMgKMMM8_Qabo-UIIwLSjIG/view?usp=sharing
