from flask import Flask, request, jsonify, Response, render_template, stream_with_context
import requests
import json, sys, time

app = Flask(__name__)

OLLAMA_BASE = "http://localhost:11434"

@app.route("/")
def index():
    return render_template("index.html")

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
        t_start = time.monotonic()
        line_num = 0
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
                        line_num += 1
                        t = time.monotonic() - t_start
                        print(f"[OLLAMA LINE] #{line_num} t={t:.3f}s len={len(line)}B", file=sys.stderr, flush=True)
                        print(f"[Actual Line] {line}")
                        yield line + b"\n"
                        t2 = time.monotonic() - t_start
                        print(f"[FLASK YIELD] #{line_num} t={t2:.3f}s (yield took {t2-t:.3f}s)", file=sys.stderr, flush=True)
        except requests.exceptions.RequestException as e:
            yield (json.dumps({"error": str(e)}) + "\n").encode()
            
    resp = Response(
        stream_with_context(generate()),
        mimetype="application/x-ndjson",
        headers={
            "X-Accel-Buffering": "no",  # disable nginx-style proxy buffering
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
    except Exception as e:
        return jsonify({"title": "New conversation"})

if __name__ == "__main__":
    app.run(debug=True, port=5000, threaded=True)