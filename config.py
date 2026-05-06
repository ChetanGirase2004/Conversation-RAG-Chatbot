# config.py — single source of truth for all settings
# Edit here; all scripts read from this file automatically.

EMBEDDING_MODEL  = "all-MiniLM-L6-v2"   # sentence-transformers model
TOPIC_THRESHOLD  = 0.50                  # cosine sim drop → new topic detected
CHECKPOINT_EVERY = 100                   # rolling message checkpoint interval
BATCH_SIZE       = 256                   # embedding batch size
SAMPLE_CONVS     = 200                   # conversations used for persona extraction

TOP_K_MSGS       = 8                     # raw message chunks to retrieve
TOP_K_TOPICS     = 5                  # topic summaries to retrieve
TOP_K_ROLLING    = 3                     # rolling summaries to retrieve

OLLAMA_MODEL     = "mistral"