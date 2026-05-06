"""
app.py
------
Flask chatbot — uses RAG retrieval + persona JSON + local Ollama Mistral.

Prerequisites:
    ollama serve        # must be running in another terminal
    ollama pull mistral

Run:
    python app.py
    open http://localhost:5000
"""

import json, sys
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from langchain_community.llms import Ollama
sys.path.insert(0, str(Path(__file__).parent))
from config import OLLAMA_MODEL
from rag.retriever import RAGRetriever

app = Flask(__name__)
CORS(app)

MODELS_DIR   = Path(__file__).parent / "models"
PERSONA_PATH = MODELS_DIR / "persona.json"

print("[app] Loading RAG retriever ...")
rag = RAGRetriever()

print("[app] Loading persona ...")
with open(PERSONA_PATH) as f:
    PERSONA = json.load(f)

print(f"[app] Connecting to Ollama ({OLLAMA_MODEL}) ...")
llm = Ollama(model=OLLAMA_MODEL)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Conversation RAG Chatbot</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: sans-serif; background: #f5f5f5; display: flex; flex-direction: column; height: 100vh; }
  header { background: #1a1a2e; color: #fff; padding: 16px 24px; font-size: 18px; font-weight: 500; }
  #chat { flex: 1; overflow-y: auto; padding: 24px; display: flex; flex-direction: column; gap: 12px; }
  .msg { max-width: 75%; padding: 12px 16px; border-radius: 12px; font-size: 15px; line-height: 1.5; }
  .user { align-self: flex-end; background: #1a1a2e; color: #fff; border-bottom-right-radius: 4px; }
  .bot  { align-self: flex-start; background: #fff; color: #222; border: 1px solid #e0e0e0; border-bottom-left-radius: 4px; }
  #form { display: flex; padding: 16px; background: #fff; border-top: 1px solid #e0e0e0; gap: 10px; }
  #input { flex: 1; padding: 12px 16px; border: 1px solid #ccc; border-radius: 8px; font-size: 15px; outline: none; }
  #input:focus { border-color: #1a1a2e; }
  button { padding: 12px 24px; background: #1a1a2e; color: #fff; border: none; border-radius: 8px; font-size: 15px; cursor: pointer; }
  .typing { color: #888; font-style: italic; }
</style>
</head>
<body>
<header>RAG Chatbot (Mistral)</header>
<div id="chat">
  <div class="msg bot">Hi! Ask me anything about the user — their habits, personality, how they talk, etc.</div>
</div>
<div id="form">
  <input id="input" type="text" placeholder="e.g. What are this user's habits?" autofocus />
  <button onclick="send()">Send</button>
</div>
<script>
  const chat = document.getElementById('chat');
  const input = document.getElementById('input');
  input.addEventListener('keydown', e => { if (e.key === 'Enter') send(); });

  function addMsg(text, cls) {
    const d = document.createElement('div');
    d.className = 'msg ' + cls;
    d.textContent = text;
    chat.appendChild(d);
    chat.scrollTop = chat.scrollHeight;
    return d;
  }

  async function send() {
    const q = input.value.trim();
    if (!q) return;
    input.value = '';
    addMsg(q, 'user');
    const typing = addMsg('Thinking...', 'bot typing');
    const res  = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: q }),
    });
    const data = await res.json();
    typing.remove();
    addMsg(data.answer, 'bot');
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

    rag_result = rag.retrieve(query)

    prompt = f"""You are an expert analyst who studied a user's conversations in depth.
Use the persona profile and retrieved conversation excerpts below to answer the question.
Base your answer only on the evidence provided — do not guess.

PERSONA:
{json.dumps(PERSONA, indent=2)}

RETRIEVED CONTEXT:
{rag_result["combined_context"]}

QUESTION: {query}"""

    answer = llm.invoke(prompt).strip()

    return jsonify({
        "answer"         : answer,
        "topic_summaries": rag_result["topic_summaries"],
        "message_chunks" : rag_result["message_chunks"],
    })


@app.route("/persona")
def persona():
    return jsonify(PERSONA)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "messages_indexed": rag.store["num_messages"]})


if __name__ == "__main__":
    app.run(debug=True, port=5000)