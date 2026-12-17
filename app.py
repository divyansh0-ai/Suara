"""Suara: a consent-first way for speakers to contribute sentences in
Indonesia's regional languages, see progress, and take their words back.

Runs with SQLite locally, or Postgres when DATABASE_URL is set (needed on
Render or Vercel, where local files are wiped on every restart).
"""
import hashlib
import json
import os
import secrets
import sqlite3
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, Response, abort, g, redirect, render_template, request, url_for

HERE = Path(__file__).parent
DATABASE_URL = os.environ.get("DATABASE_URL", "")
USE_PG = DATABASE_URL.startswith(("postgres://", "postgresql://"))
SQLITE_PATH = os.environ.get("SQLITE_PATH", str(HERE / "suara.db"))
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")      # export is off unless this is set
REPO_URL = os.environ.get("REPO_URL", "https://github.com/divyansh0-ai/Suara")
GOAL_PER_LANGUAGE = int(os.environ.get("GOAL_PER_LANGUAGE", "200"))
MAX_TEXT = 500
MAX_PER_HOUR = 30  # per visitor, to slow down spam

# The 10 regional languages in the NusaX dataset, so new data lines up with it.
LANGUAGES = {
    "jav": "Javanese (Basa Jawa)",
    "sun": "Sundanese (Basa Sunda)",
    "ban": "Balinese (Basa Bali)",
    "min": "Minangkabau (Baso Minang)",
    "mad": "Madurese (Basa Madhura)",
    "bjn": "Banjarese (Bahasa Banjar)",
    "bug": "Buginese (Basa Ugi)",
    "ace": "Acehnese (Bahsa Acèh)",
    "bbc": "Toba Batak (Hata Batak Toba)",
    "nij": "Ngaju (Bahasa Ngaju)",
}
LICENSES = {
    "CC-BY-4.0": "CC BY 4.0: anyone may reuse it if they credit the project",
    "CC-BY-SA-4.0": "CC BY-SA 4.0: as above, and changes must be shared the same way",
    "CC0-1.0": "CC0: no conditions",
}
# Simple everyday Indonesian sentences to translate, so the data is parallel
# across languages. [Check with a native speaker before outreach.]
PROMPTS = {
    "p01": "Saya pergi ke pasar pagi ini.",
    "p02": "Harga beras naik minggu ini.",
    "p03": "Anak-anak bermain di lapangan setelah sekolah.",
    "p04": "Jalan di desa kami rusak saat musim hujan.",
    "p05": "Kami butuh air bersih di kampung.",
    "p06": "Ibu saya memasak nasi goreng untuk makan malam.",
    "p07": "Sekolah kami perlu lebih banyak buku.",
    "p08": "Besok saya akan membantu tetangga memperbaiki rumahnya.",
}

app = Flask(__name__)
_recent = defaultdict(deque)  # visitor -> submit times, in memory only


# ---------------------------------------------------------------- database
def db():
    if "db" not in g:
        if USE_PG:
            import psycopg
            g.db = psycopg.connect(DATABASE_URL)
        else:
            g.db = sqlite3.connect(SQLITE_PATH)
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def run(sql, params=(), fetch=False):
    """Run SQL written with ? placeholders on either SQLite or Postgres."""
    if USE_PG:
        sql = sql.replace("?", "%s")
    cur = db().cursor()
    cur.execute(sql, params)
    rows = cur.fetchall() if fetch else None
    db().commit()
    return rows


SCHEMA = """
CREATE TABLE IF NOT EXISTS contributions (
    id TEXT PRIMARY KEY,
    lang TEXT NOT NULL,
    prompt_id TEXT,
    text TEXT,
    pseudonym TEXT,
    consent_train INTEGER NOT NULL,
    consent_publish INTEGER NOT NULL,
    license TEXT,
    withdraw_hash TEXT NOT NULL,
    withdrawn INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    withdrawn_at TEXT
)
"""


def init_db():
    with app.app_context():
        run(SCHEMA)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def hash_code(code: str) -> str:
    return hashlib.sha256(code.strip().upper().encode()).hexdigest()


def stats():
    rows = run("SELECT lang, COUNT(*) FROM contributions WHERE withdrawn = 0 GROUP BY lang",
               fetch=True)
    counts = {code: 0 for code in LANGUAGES}
    for lang, n in rows:
        counts[lang] = n
    withdrawn = run("SELECT COUNT(*) FROM contributions WHERE withdrawn = 1", fetch=True)[0][0]
    total = sum(counts.values())
    langs = sorted(LANGUAGES, key=lambda c: -counts[c])
    return {"counts": counts, "total": total, "withdrawn": withdrawn, "order": langs}


def too_many(visitor: str) -> bool:
    q, cutoff = _recent[visitor], time.time() - 3600
    while q and q[0] < cutoff:
        q.popleft()
    if len(q) >= MAX_PER_HOUR:
        return True
    q.append(time.time())
    return False


# ---------------------------------------------------------------- pages
@app.context_processor
def globals_for_templates():
    return {"LANGUAGES": LANGUAGES, "REPO_URL": REPO_URL, "GOAL": GOAL_PER_LANGUAGE}


@app.get("/")
def home():
    return render_template("home.html", s=stats())


@app.route("/contribute", methods=["GET", "POST"])
def contribute():
    prompt_id = request.values.get("prompt") or secrets.choice(list(PROMPTS))
    if prompt_id not in PROMPTS:
        prompt_id = "p01"
    form, errors = request.form, []
    if request.method == "POST":
        if form.get("website"):  # hidden field only bots fill in
            abort(400)
        lang = form.get("lang", "")
        text = " ".join(form.get("text", "").split())
        mode = form.get("mode", "translate")
        train = form.get("consent_train") == "yes"
        publish = form.get("consent_publish") == "yes"
        license_ = form.get("license") if publish else None
        if lang not in LANGUAGES:
            errors.append("Choose a language.")
        if not text:
            errors.append("Write a sentence.")
        if len(text) > MAX_TEXT:
            errors.append(f"Keep it under {MAX_TEXT} characters.")
        if publish and license_ not in LICENSES:
            errors.append("Choose a license, or untick publishing.")
        if not (form.get("own_words") and form.get("adult")):
            errors.append("Tick both confirmation boxes.")
        if not (train or publish):
            errors.append("Allow at least one use, or the sentence can't help the project.")
        visitor = request.headers.get("X-Forwarded-For", request.remote_addr or "").split(",")[0]
        if not errors and too_many(visitor):
            errors.append("Too many sentences from you in the last hour. Please try later.")
        if not errors:
            code = secrets.token_hex(4).upper()  # 8 characters, shown once
            pseudonym = form.get("pseudonym", "").strip()[:40] or None
            run("INSERT INTO contributions (id, lang, prompt_id, text, pseudonym, consent_train,"
                " consent_publish, license, withdraw_hash, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (uuid.uuid4().hex, lang, prompt_id if mode == "translate" else None, text,
                 pseudonym, int(train), int(publish), license_, hash_code(code), now()))
            return render_template("thanks.html", code=code, lang=LANGUAGES[lang])
    return render_template("contribute.html", prompt_id=prompt_id, prompt=PROMPTS[prompt_id],
                           licenses=LICENSES, errors=errors, form=form)


@app.route("/withdraw", methods=["GET", "POST"])
def withdraw():
    message = None
    if request.method == "POST":
        code = request.form.get("code", "")
        rows = run("SELECT id FROM contributions WHERE withdraw_hash = ? AND withdrawn = 0",
                   (hash_code(code),), fetch=True)
        if rows:
            # Delete the words themselves; keep only an empty record so counts stay honest.
            run("UPDATE contributions SET text = NULL, pseudonym = NULL, withdrawn = 1,"
                " withdrawn_at = ? WHERE id = ?", (now(), rows[0][0]))
            message = ("done", "Your sentence has been deleted. It won't be used for training "
                               "or published.")
        else:
            message = ("error", "No sentence matches that code, or it was already withdrawn.")
    return render_template("withdraw.html", message=message)


@app.get("/scores")
def scores():
    data = json.loads((HERE / "scores.json").read_text())
    return render_template("scores.html", d=data)


@app.get("/privacy")
def privacy():
    return render_template("privacy.html")


@app.get("/api/stats")
def api_stats():
    return stats()


@app.get("/admin/export")
def export():
    """Download consented data as JSON Lines. kind=train or kind=public."""
    if not ADMIN_TOKEN or not secrets.compare_digest(
            request.headers.get("X-Admin-Token", ""), ADMIN_TOKEN):
        abort(404)
    kind = request.args.get("kind", "train")
    column = "consent_train" if kind == "train" else "consent_publish"
    rows = run(f"SELECT id, lang, prompt_id, text, license FROM contributions"
               f" WHERE withdrawn = 0 AND {column} = 1 ORDER BY created_at", fetch=True)
    lines = []
    for id_, lang, prompt_id, text, license_ in rows:
        item = {"id": id_, "lang": lang, "text": text,
                "source_id": prompt_id, "source_text": PROMPTS.get(prompt_id)}
        if kind == "public":
            item["license"] = license_
        lines.append(json.dumps(item, ensure_ascii=False))
    return Response("\n".join(lines) + "\n", mimetype="application/x-ndjson")


init_db()

if __name__ == "__main__":
    app.run(debug=True)
