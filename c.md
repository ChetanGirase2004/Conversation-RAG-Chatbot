"""
app.py  —  Round 2 upgraded chatbot
-------------------------------------
Integrates all 4 parts:
  Part 1 — Persona drift timeline (GET /drift)
  Part 2 — Offline intent classifier (auto-applied to every message)
  Part 3 — Conflict-aware RAG resolver (triggered on conflict queries)
  Part 4 — System design doc (GET /system-design)

Run:
    ollama serve       # Terminal 1
    python app.py      # Terminal 2 → http://localhost:5000
"""

import json, sys
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from langchain_community.llms import Ollama

sys.path.insert(0, str(Path(__file__).parent))
from config import OLLAMA_MODEL
from rag.retriever import RAGRetriever
from intent_classifier.classifier import IntentClassifier
from conflict_resolver.resolver import ConflictResolver

app = Flask(__name__)
CORS(app)

MODELS_DIR   = Path(__file__).parent / "models"
PERSONA_PATH = MODELS_DIR / "persona.json"
DRIFT_PATH   = MODELS_DIR / "drift_timeline.json"

print("[app] Loading RAG retriever ...")
rag = RAGRetriever()

print("[app] Loading persona ...")
with open(PERSONA_PATH) as f:
    PERSONA = json.load(f)

print("[app] Loading drift timeline ...")
DRIFT_TIMELINE = []
if DRIFT_PATH.exists():
    with open(DRIFT_PATH) as f:
        DRIFT_TIMELINE = json.load(f)

print("[app] Loading intent classifier ...")
intent_clf = IntentClassifier()

print("[app] Loading conflict resolver ...")
resolver = ConflictResolver()

print(f"[app] Connecting to Ollama ({OLLAMA_MODEL}) ...")
llm = Ollama(model=OLLAMA_MODEL, num_predict=1024)

# Trigger words that activate the conflict resolver
CONFLICT_TRIGGERS = [
    "did i mention", "have i talked about", "what did i say about",
    "anything about", "ever mention", "tell you about",
]

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAG Chatbot — Round 2</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:sans-serif;background:#f0f2f5;display:flex;flex-direction:column;height:100vh}
  header{background:#1a1a2e;color:#fff;padding:14px 24px;display:flex;justify-content:space-between;align-items:center}
  header span{font-size:18px;font-weight:600}
  header small{font-size:12px;opacity:.7}
  #chat{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:12px}
  .msg{max-width:78%;padding:12px 16px;border-radius:14px;font-size:14px;line-height:1.6}
  .user{align-self:flex-end;background:#1a1a2e;color:#fff}
  .bot{align-self:flex-start;background:#fff;border:1px solid #ddd;white-space:pre-wrap}
  .meta{font-size:11px;opacity:.55;margin-top:6px}
  .badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:600;margin-right:4px}
  .badge-reminder{background:#fff3cd;color:#856404}
  .badge-emotional{background:#f8d7da;color:#842029}
  .badge-action{background:#d1ecf1;color:#0c5460}
  .badge-smalltalk{background:#d4edda;color:#155724}
  .badge-unknown{background:#e2e3e5;color:#383d41}
  .badge-conflict{background:#f8d7da;color:#842029}
  #form{display:flex;padding:14px;background:#fff;border-top:1px solid #ddd;gap:10px}
  #input{flex:1;padding:11px 16px;border:1px solid #ccc;border-radius:8px;font-size:14px;outline:none}
  #input:focus{border-color:#1a1a2e}
  button{padding:11px 22px;background:#1a1a2e;color:#fff;border:none;border-radius:8px;font-size:14px;cursor:pointer}
  .typing{color:#888;font-style:italic}
</style>
</head>
<body>
<header>
  <span>RAG Chatbot — Round 2</span>
  <small>Intent aware · Drift tracking · Conflict resolver</small>
</header>
<div id="chat">
  <div class="msg bot">Hi! Ask me anything about the user. I detect your intent automatically and resolve conflicting context intelligently.</div>
</div>
<div id="form">
  <input id="input" type="text" placeholder="e.g. Did I mention anything about my sister?" autofocus/>
  <button onclick="send()">Send</button>
</div>
<script>
const chat=document.getElementById('chat');
const input=document.getElementById('input');
input.addEventListener('keydown',e=>{if(e.key==='Enter')send()});

const BADGE={
  'reminder':'badge-reminder','emotional-support':'badge-emotional',
  'action-item':'badge-action','small-talk':'badge-smalltalk','unknown':'badge-unknown'
};

function addMsg(html,cls){
  const d=document.createElement('div');
  d.className='msg '+cls;
  d.innerHTML=html;
  chat.appendChild(d);
  chat.scrollTop=chat.scrollHeight;
  return d;
}

async function send(){
  const q=input.value.trim();
  if(!q)return;
  input.value='';
  addMsg(q,'user');
  const typing=addMsg('Thinking...','bot typing');
  const res=await fetch('/chat',{
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({query:q})
  });
  const d=await res.json();
  typing.remove();
  const badgeClass=BADGE[d.intent]||'badge-unknown';
  const conflictBadge=d.conflict_detected?'<span class="badge badge-conflict">⚠️ Conflict</span>':'';
  const html=`<span class="badge ${badgeClass}">${d.intent}</span>${conflictBadge}<br><br>${d.answer.replace(/\n/g,'<br>')}
    <div class="meta">Intent confidence: ${(d.confidence*100).toFixed(0)}% · ${d.latency_ms}ms</div>`;
  addMsg(html,'bot');
}
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/chat", methods=["POST"])
def chat():
    data  = request.get_json(force=True)
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"error": "empty query"}), 400

    # Part 2 — classify intent
    intent_result    = intent_clf.predict(query)
    intent           = intent_result["intent"]
    confidence       = intent_result["confidence"]
    latency_ms       = intent_result["latency_ms"]

    # Part 3 — check if conflict resolver should handle this query
    query_lower      = query.lower()
    use_resolver     = any(trigger in query_lower for trigger in CONFLICT_TRIGGERS)
    conflict_detected = False

    if use_resolver:
        resolve_result  = resolver.resolve(query)
        rag_context     = resolve_result["answer"]
        conflict_detected = resolve_result["warning"] is not None
    else:
        rag_result  = rag.retrieve(query)
        rag_context = rag_result["combined_context"]

    # Build intent-aware system prompt
    intent_instructions = {
        "reminder"         : "The user is setting a reminder. Acknowledge it clearly and confirm what needs to be remembered.",
        "emotional-support": "The user needs emotional support. Be warm, empathetic, and non-judgmental. Prioritise emotional context from conversations.",
        "action-item"      : "The user wants something done. Be direct and action-oriented in your response.",
        "small-talk"       : "This is casual conversation. Keep the tone light and friendly.",
        "unknown"          : "Answer factually and concisely.",
    }
    intent_hint = intent_instructions.get(intent, "")

    prompt = f"""You are an expert analyst who studied a user's conversations in depth.
{intent_hint}
Use the persona and retrieved context below. Base answers only on evidence — say so if something is not clear.

PERSONA:
{json.dumps(PERSONA, indent=2)}

RETRIEVED CONTEXT:
{rag_context}

QUESTION: {query}"""

    answer = llm.invoke(prompt).strip()

    return jsonify({
        "answer"           : answer,
        "intent"           : intent,
        "confidence"       : confidence,
        "latency_ms"       : latency_ms,
        "conflict_detected": conflict_detected,
    })


@app.route("/drift")
def drift():
    """Returns the full persona drift timeline."""
    return jsonify(DRIFT_TIMELINE)


@app.route("/drift/summary")
def drift_summary():
    """Returns just the days where mood changed."""
    changed = [d for d in DRIFT_TIMELINE if d.get("mood_changed")]
    return jsonify({"total_days": len(DRIFT_TIMELINE), "drift_events": changed})


@app.route("/persona")
def persona():
    return jsonify(PERSONA)


@app.route("/health")
def health():
    return jsonify({
        "status"          : "ok",
        "messages_indexed": rag.store["num_messages"],
        "drift_days"      : len(DRIFT_TIMELINE),
        "intent_labels"   : ["reminder","emotional-support","action-item","small-talk","unknown"],
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)