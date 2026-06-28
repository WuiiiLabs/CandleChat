import sqlite3
import time
import uuid
from contextlib import closing

from flask import Flask, request, jsonify, Response, render_template, stream_with_context, g
import requests
import json

app = Flask(__name__)

OLLAMA_BASE = "http://localhost:11434"
DB_PATH = "chat.db"


# ══════════════════════════════════════════════════
# DATABASE
# ══════════════════════════════════════════════════
def get_db():
    db = getattr(g, "_db", None)
    if db is None:
        db = g._db = sqlite3.connect(DB_PATH)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
    return db


@app.teardown_appcontext
def close_db(exc):
    db = getattr(g, "_db", None)
    if db is not None:
        db.close()


def init_db():
    with closing(sqlite3.connect(DB_PATH)) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS chats (
                id          TEXT PRIMARY KEY,
                title       TEXT NOT NULL DEFAULT 'New conversation',
                created_at  INTEGER NOT NULL,
                updated_at  INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id          TEXT PRIMARY KEY,
                chat_id     TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                role        TEXT NOT NULL CHECK(role IN ('user','assistant','system')),
                content     TEXT NOT NULL,
                thinking    TEXT,
                created_at  INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_chat_id ON messages(chat_id);
        """)
        db.commit()


def now_ms():
    return int(time.time() * 1000)


def new_id():
    return uuid.uuid4().hex


def chat_row_to_dict(row):
    return {"id": row["id"], "title": row["title"], "createdAt": row["created_at"], "updatedAt": row["updated_at"]}


def msg_row_to_dict(row):
    d = {"id": row["id"], "role": row["role"], "content": row["content"], "createdAt": row["created_at"]}
    if row["thinking"]:
        d["thinking"] = row["thinking"]
    return d


# ══════════════════════════════════════════════════
# PAGES
# ══════════════════════════════════════════════════
@app.route("/")
def index():
    return render_template("index.html")


# ══════════════════════════════════════════════════
# CHAT CRUD (SQLite-backed)
# ══════════════════════════════════════════════════
@app.route("/api/chats", methods=["GET"])
def list_chats():
    db = get_db()
    rows = db.execute("SELECT * FROM chats ORDER BY updated_at DESC").fetchall()
    return jsonify([chat_row_to_dict(r) for r in rows])


@app.route("/api/chats", methods=["POST"])
def create_chat():
    body = request.get_json(silent=True) or {}
    db = get_db()
    cid = new_id()
    t = now_ms()
    title = (body.get("title") or "New conversation").strip() or "New conversation"
    db.execute("INSERT INTO chats (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)", (cid, title, t, t))
    db.commit()
    return jsonify({"id": cid, "title": title, "createdAt": t, "updatedAt": t}), 201


@app.route("/api/chats/<chat_id>", methods=["GET"])
def get_chat(chat_id):
    db = get_db()
    chat = db.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
    if not chat:
        return jsonify({"error": "Chat not found"}), 404
    msgs = db.execute(
        "SELECT * FROM messages WHERE chat_id = ? ORDER BY created_at ASC, rowid ASC", (chat_id,)
    ).fetchall()
    data = chat_row_to_dict(chat)
    data["messages"] = [msg_row_to_dict(m) for m in msgs]
    return jsonify(data)


@app.route("/api/chats/<chat_id>", methods=["PUT"])
def update_chat(chat_id):
    body = request.get_json(silent=True) or {}
    db = get_db()
    chat = db.execute("SELECT id FROM chats WHERE id = ?", (chat_id,)).fetchone()
    if not chat:
        return jsonify({"error": "Chat not found"}), 404
    if "title" in body:
        title = (body.get("title") or "").strip() or "New conversation"
        db.execute("UPDATE chats SET title = ?, updated_at = ? WHERE id = ?", (title, now_ms(), chat_id))
    else:
        db.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now_ms(), chat_id))
    db.commit()
    row = db.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
    return jsonify(chat_row_to_dict(row))


@app.route("/api/chats/<chat_id>", methods=["DELETE"])
def delete_chat(chat_id):
    db = get_db()
    db.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
    db.commit()
    return jsonify({"ok": True})


@app.route("/api/chats/<chat_id>/messages", methods=["POST"])
def add_message(chat_id):
    body = request.get_json(silent=True) or {}
    role = body.get("role")
    content = body.get("content", "")
    thinking = body.get("thinking")
    if role not in ("user", "assistant", "system"):
        return jsonify({"error": "role must be user, assistant, or system"}), 400
    db = get_db()
    chat = db.execute("SELECT id FROM chats WHERE id = ?", (chat_id,)).fetchone()
    if not chat:
        return jsonify({"error": "Chat not found"}), 404
    mid = new_id()
    t = now_ms()
    db.execute(
        "INSERT INTO messages (id, chat_id, role, content, thinking, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (mid, chat_id, role, content, thinking, t),
    )
    db.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (t, chat_id))
    db.commit()
    resp = {"id": mid, "role": role, "content": content, "createdAt": t}
    if thinking:
        resp["thinking"] = thinking
    return jsonify(resp), 201


@app.route("/api/chats/<chat_id>/messages", methods=["DELETE"])
def clear_messages(chat_id):
    db = get_db()
    db.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
    db.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now_ms(), chat_id))
    db.commit()
    return jsonify({"ok": True})


# ══════════════════════════════════════════════════
# OLLAMA PROXY (unchanged behavior — verified working via timing probe)
# ══════════════════════════════════════════════════
@app.route("/api/models")
def models():
    base = (request.args.get("base") or OLLAMA_BASE).rstrip("/")
    try:
        r = requests.get(f"{base}/api/tags", timeout=5)
        return jsonify(r.json())
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.get_json(silent=True) or {}
    # base_url is for routing *our* request to the right Ollama instance —
    # it isn't a real Ollama API field, so strip it before forwarding upstream.
    base = (body.pop("base_url", None) or OLLAMA_BASE).rstrip("/")

    def generate():
        try:
            with requests.post(
                f"{base}/api/chat",
                json=body,
                stream=True,
                timeout=120
            ) as r:
                if r.status_code >= 400:
                    detail = r.text.strip()
                    yield (json.dumps({"error": f"Ollama returned {r.status_code}: {detail}"}) + "\n").encode()
                    return
                for line in r.iter_lines():
                    if line:
                        yield line + b"\n"
        except requests.exceptions.RequestException as e:
            yield (json.dumps({"error": str(e)}) + "\n").encode()

    resp = Response(
        stream_with_context(generate()),
        mimetype="application/x-ndjson",
        headers={
            "X-Accel-Buffering": "no",  
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )
    # Tell Werkzeug not to buffer/consume the generator itself.
    resp.direct_passthrough = True
    return resp


@app.route("/api/rename", methods=["POST"])
def rename():
    """Ask the model to generate a short title from the first user message."""
    body = request.get_json(silent=True) or {}
    user_msg = body.get("message", "")
    model = body.get("model", "")
    base = (body.get("base_url") or OLLAMA_BASE).rstrip("/")

    if not model or not user_msg:
        return jsonify({"title": "New conversation"})

    try:
        r = requests.post(f"{base}/api/chat", json={
            "model": model,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": "Generate a very short conversation title (4-6 words max, no quotes, no punctuation at end) for the following user message. Reply with ONLY the title, nothing else."
                },
                {"role": "user", "content": user_msg}
            ],
            "options": {"temperature": 0.3, "num_predict": 20}
        }, timeout=15)
        data = r.json()
        title = data.get("message", {}).get("content", "").strip().strip('"').strip("'")
        return jsonify({"title": title or "New conversation"})
    except Exception:
        return jsonify({"title": "New conversation"})


if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=5000, threaded=True)