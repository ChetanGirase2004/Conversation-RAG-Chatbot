# Conversation RAG Chatbot

A fully local RAG (Retrieval-Augmented Generation) system built on 11,000 real conversations.
Uses FAISS vector search + topic checkpoints + user persona extraction to answer questions about a user — powered by local Ollama Mistral (no API key needed).

---

## How Topic Detection Works
Each message is embedded using `sentence-transformers/all-MiniLM-L6-v2` (CUDA-accelerated if available).
Consecutive message embeddings are compared via cosine similarity.
When similarity drops below **0.50**, a new topic segment begins.
Each segment gets a summary and its centroid embedding stored for retrieval.

## How Retrieval Works
Queries are embedded using the same model. Three retrieval paths run in parallel:
1. **FAISS flat inner-product search** → top-8 raw message chunks
2. **Cosine similarity over topic checkpoint centroids** → top-3 topic summaries
3. **Cosine similarity over rolling 100-message checkpoint centroids** → top-2 rolling summaries

All three are combined into a single context block and injected into the Mistral prompt.

## How Persona Is Built
The first 200 conversations are passed to local Ollama Mistral with a structured prompt.
Mistral extracts: habits, personal facts, personality traits, and communication style
based **only on explicit signals** in the text — no guessing.
Saved as `models/persona.json` and reused on every query.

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

## Training (Run Once)

```bash
# Terminal 1 — start Ollama
ollama serve

# Terminal 2
python rag/train_rag.py        # builds FAISS index + checkpoints
python persona/extractor.py    # extracts persona JSON
```

Training takes ~5-15 min on CPU, ~1-3 min on GPU.

## Running the Chatbot

```bash
# Terminal 1
ollama run mistral

# Terminal 2
python main.py
# Open http://localhost:5000
```

## Example Questions
- "What kind of person is this user?"
- "What are their habits?"
- "How do they communicate?"
- "What career would suit this user?"
- "If this user walked into a room, how would they introduce themselves?"

## Project Structure

```
project/
├── data/
│   └── conversations.csv
├── rag/
│   ├── parser.py          # CSV → message dicts
│   ├── train_rag.py       # embed + topic/rolling checkpoints + FAISS
│   └── retriever.py       # load index + retrieve context
├── persona/
│   └── extractor.py       # Mistral-based persona extraction
├── models/                # generated after training
│   ├── faiss.index
│   ├── rag_store.pkl
│   └── persona.json
├── config.py              # all settings in one place
├── app.py                 # Flask chatbot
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
