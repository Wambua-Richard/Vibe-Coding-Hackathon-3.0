import os
import hashlib
import json
import time
from typing import List, Dict

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import requests
import mysql.connector
from mysql.connector import pooling
from dotenv import load_dotenv

load_dotenv()

HF_API_TOKEN = os.getenv("HF_API_TOKEN")
# Question generation model (text2text). You can switch to another QG model if preferred.
HF_QG_MODEL = "valhalla/t5-base-qg-hl"
# Question answering model (SQuAD-style QA).
HF_QA_MODEL = "deepset/roberta-base-squad2"

DB_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.getenv("MYSQL_USER"),
    "password": os.getenv("MYSQL_PASSWORD"),
    "database": os.getenv("MYSQL_DATABASE"),
}

# Basic validation
if not HF_API_TOKEN:
    raise RuntimeError("HF_API_TOKEN missing. Add it to your .env file.")

# Connection pool for MySQL
cnx_pool = pooling.MySQLConnectionPool(pool_name="studybuddy_pool", pool_size=5, **DB_CONFIG)

# Initialize Flask
app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app, resources={r"/api/*": {"origins": "*"}})

# Create table if not exists
def init_db():
    cnx = cnx_pool.get_connection()
    try:
        cur = cnx.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS flashcards (
              id INT AUTO_INCREMENT PRIMARY KEY,
              question TEXT NOT NULL,
              answer TEXT NOT NULL,
              source_hash CHAR(64) NULL,
              created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """)
        cnx.commit()
    finally:
        cur.close()
        cnx.close()

init_db()

def hf_inference(model: str, payload: dict, retries: int = 3, timeout: int = 30):
    """Call Hugging Face Inference API with simple retry."""
    url = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {HF_API_TOKEN}", "Content-Type": "application/json"}
    for attempt in range(retries):
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        # Some models may still be loading; handle 503 by simple backoff
        if resp.status_code == 503 and attempt < retries - 1:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    return []

def generate_questions(notes: str, num_questions: int = 5) -> List[str]:
    """
    Use a T5-based question generation model.
    Many T5 QG models respond to 'generate questions:' prefix.
    """
    prompt = f"generate questions: {notes.strip()}"
    data = hf_inference(
        HF_QG_MODEL,
        {
            "inputs": prompt,
            "parameters": {
                "max_length": 128,
                "num_return_sequences": num_questions,
                "temperature": 0.9,
                "top_p": 0.95,
                "do_sample": True
            }
        }
    )
    # Responses are typically a list of dicts with 'generated_text'
    questions = []
    if isinstance(data, list):
        for item in data:
            text = (item.get("generated_text") or "").strip()
            # Split off extra text if a model returns multiple lines in one sequence
            parts = [p.strip(" -•\n\r\t") for p in text.split("\n") if p.strip()]
            for p in parts:
                if p and p not in questions:
                    questions.append(p)
    # Limit to requested number
    return questions[:num_questions]

def answer_question(question: str, context: str) -> str:
    """
    Use a SQuAD-style QA model to extract a short answer from the context.
    """
    data = hf_inference(
        HF_QA_MODEL,
        {
            "inputs": {
                "question": question,
                "context": context
            }
        }
    )
    # Typical QA output: dict with 'answer' or list with best 'answer'
    if isinstance(data, dict) and "answer" in data:
        return (data["answer"] or "").strip()
    if isinstance(data, list) and data and isinstance(data[0], dict) and "answer" in data[0]:
        return (data[0]["answer"] or "").strip()
    return ""

def source_hash(notes: str) -> str:
    return hashlib.sha256(notes.encode("utf-8")).hexdigest()

@app.route("/")
def index():
    # Serve the frontend
    return send_from_directory(app.static_folder, "index.html")

@app.route("/api/generate", methods=["POST"])
def api_generate():
    payload = request.get_json(silent=True) or {}
    notes = (payload.get("notes") or "").strip()
    if not notes:
        return jsonify({"error": "Notes are required."}), 400

    try:
        questions = generate_questions(notes, num_questions=5)
        qa_pairs: List[Dict[str, str]] = []
        for q in questions:
            ans = answer_question(q, notes)
            # Ensure non-empty; fall back to "See notes" if no confident span found
            qa_pairs.append({
                "question": q,
                "answer": ans if ans else "Review the notes for context."
            })
        return jsonify({
            "cards": qa_pairs,
            "source_hash": source_hash(notes)
        })
    except requests.HTTPError as e:
        return jsonify({"error": f"Hugging Face API error: {str(e)}"}), 502
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500

@app.route("/api/flashcards", methods=["POST"])
def api_save_flashcards():
    payload = request.get_json(silent=True) or {}
    cards = payload.get("cards") or []
    s_hash = (payload.get("source_hash") or "")[:64] or None

    if not isinstance(cards, list) or not cards:
        return jsonify({"error": "cards must be a non-empty list."}), 400

    cnx = cnx_pool.get_connection()
    try:
        cur = cnx.cursor()
        cur.executemany(
            "INSERT INTO flashcards (question, answer, source_hash) VALUES (%s, %s, %s)",
            [(c.get("question", "").strip(), c.get("answer", "").strip(), s_hash) for c in cards]
        )
        cnx.commit()
        return jsonify({"saved": len(cards)})
    finally:
        cur.close()
        cnx.close()

@app.route("/api/flashcards", methods=["GET"])
def api_list_flashcards():
    # Optional query param: ?hash=... to filter by specific source
    s_hash = request.args.get("hash", default=None, type=str)
    cnx = cnx_pool.get_connection()
    try:
        cur = cnx.cursor(dictionary=True)
        if s_hash:
            cur.execute(
                "SELECT id, question, answer, source_hash, created_at FROM flashcards WHERE source_hash=%s ORDER BY id DESC LIMIT 100",
                (s_hash,)
            )
        else:
            cur.execute(
                "SELECT id, question, answer, source_hash, created_at FROM flashcards ORDER BY id DESC LIMIT 100"
            )
        rows = cur.fetchall()
        return jsonify({"cards": rows})
    finally:
        cur.close()
        cnx.close()

if __name__ == "__main__":
    # Run dev server
    app.run(host="0.0.0.0", port=5000, debug=True)
