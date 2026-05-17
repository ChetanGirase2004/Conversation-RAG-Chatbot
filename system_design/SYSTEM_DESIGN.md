# System Design: Sync Architecture for Conversation RAG Chatbot

## Overview
This document describes the sync architecture for the Conversation RAG Chatbot —
what lives on-device, what syncs to the cloud, and how conflicts are resolved.

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────┐
│                   USER DEVICE                        │
│                                                      │
│  ┌──────────────┐    ┌──────────────────────────┐   │
│  │ conversations│    │     LOCAL MODELS          │   │
│  │    .csv      │───▶│  faiss.index  (~50MB)    │   │
│  │  (raw data)  │    │  rag_store.pkl (~200MB)  │   │
│  └──────────────┘    │  intent_classifier.pkl   │   │
│                      │  persona.json            │   │
│  ┌──────────────┐    │  drift_timeline.json     │   │
│  │  Ollama LLM  │    └──────────────────────────┘   │
│  │  (Mistral)   │              │                     │
│  │  fully local │         sync ▼                     │
│  └──────────────┘    ┌──────────────────────────┐   │
│         │            │     SYNC LAYER            │   │
│         └───────────▶│  (runs on schedule/event) │   │
│                      └──────────┬───────────────┘   │
└─────────────────────────────────┼───────────────────┘
                                  │ HTTPS (encrypted)
                         ┌────────▼──────────┐
                         │   CLOUD STORAGE    │
                         │  (e.g. S3 / GCS)  │
                         │                   │
                         │  persona.json  ✓  │
                         │  drift_timeline ✓ │
                         │  faiss.index   ✗  │  ← stays local (too large)
                         │  rag_store.pkl ✗  │  ← stays local (private)
                         │  conversations ✗  │  ← never leaves device
                         └───────────────────┘
```

---

## What Stays Local (Never Synced)

| File | Reason |
|---|---|
| `conversations.csv` | Raw private conversations — privacy-sensitive, never uploaded |
| `rag_store.pkl` | Contains full message text — too large (~200MB) + private |
| `faiss.index` | Too large to sync frequently; rebuilt from local data |
| `Ollama / Mistral` | Local LLM — inference never leaves the device |

---

## What Syncs to Cloud

| File | Sync trigger | Direction |
|---|---|---|
| `persona.json` | After each extractor run | Device → Cloud |
| `drift_timeline.json` | Daily / after new conversations | Device → Cloud |
| `intent_classifier.pkl` | When model is retrained | Cloud → Device |
| App settings / config | On change | Bidirectional |

---

## Sync Flow

```
1. New conversations arrive on device
        │
        ▼
2. train_rag.py runs locally
   → updates faiss.index + rag_store.pkl (local only)
        │
        ▼
3. extractor.py runs locally (Ollama)
   → updates persona.json
        │
        ▼
4. detector.py runs locally
   → updates drift_timeline.json
        │
        ▼
5. Sync service uploads:
   persona.json + drift_timeline.json → Cloud
        │
        ▼
6. Other devices / dashboard pull latest persona + drift
```

---

## Conflict Resolution Strategy

### Persona conflicts (e.g. device A says "morning person", device B says "night owl"):
- **Winner**: most recent timestamp wins
- Flag conflict in drift_timeline with `"conflict": true`
- Keep both versions in history — do not overwrite old data

### RAG chunk conflicts (same entity, contradictory context):
- Handled by `conflict_resolver/resolver.py`
- Rank by: recency (30%) + emotional weight (20%) + semantic similarity (50%)
- Surface contradictions to user with ⚠️ warning
- Never silently merge contradictory facts

### Config conflicts:
- Server version always wins (cloud → device)
- Local overrides are stored separately and re-applied after sync

---

## On-Device Storage Breakdown

```
models/
├── faiss.index          ~50 MB   (vectors only, no text)
├── rag_store.pkl        ~200 MB  (messages + summaries)
├── intent_classifier.pkl  ~2 MB  (TF-IDF + LR model)
├── persona.json           <1 MB  (structured JSON)
└── drift_timeline.json    <5 MB  (per-day entries)

Total on-device: ~260 MB
Total synced to cloud: <6 MB
```

---

## Key Design Decisions

**Why keep RAG fully local?**
Conversation data is private. Sending messages to a cloud API (OpenAI, Gemini)
violates privacy expectations. Ollama + local FAISS means zero data leaves the device.

**Why sync only persona + drift?**
These are derived, anonymised summaries — not raw messages.
They are small (<6MB total) and useful across devices/dashboards.

**Why TF-IDF + LR for intent classification?**
A fine-tuned BERT would be more accurate but is 400MB+.
TF-IDF + LR achieves >90% accuracy on 5 intent classes at <5ms inference,
fits in 2MB, and runs on any CPU — matching the <50MB, <200ms requirement exactly.

---

## Simple Architecture Diagram (hand-drawn equivalent)

```
[Device]──(local)──[Ollama]──[FAISS]──[Flask API]──[Browser]
                                │
                           (sync: persona
                            + drift only)
                                │
                           [Cloud Store]──[Dashboard / Other devices]
```