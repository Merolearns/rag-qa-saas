"""RAG Q&A SaaS: upload documents, ask questions, get cited answers.

Retrieval is BM25 over chunks of the user's own documents and answers
are extractive quotes with citations (see engine.py). No model calls,
no external AI keys, no external assets.
"""

import os
import re
import secrets
from functools import wraps

from flask import (
    Flask, abort, flash, g, jsonify, redirect, render_template,
    request, session, url_for,
)

import engine
from store import Store, check_password

DEMO_EMAIL = "demo@ragqa.local"
DEMO_PASSWORD = "demo-password-123"
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_UPLOAD = engine.MAX_BYTES
SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "data", "samples")
SAMPLES = {
    "remote-work": ("Remote Work Policy", "remote_work_policy.txt"),
    "photosynthesis": ("How Photosynthesis Works", "photosynthesis.txt"),
    "http-caching": ("HTTP Caching Explained", "http_caching.txt"),
    "personal-finance": ("Personal Finance Basics", "personal_finance.txt"),
}
TAGLINE = "Upload documents, ask questions, and get answers quoted from your own files - with citations."
SEED_QUESTIONS = [
    "How many days per week can employees work remotely?",
    "What does the no-cache directive actually mean?",
    "How much emergency fund should I build before investing?",
]


def load_sample(key):
    _, filename = SAMPLES[key]
    with open(os.path.join(SAMPLE_DIR, filename), encoding="utf-8") as fh:
        return fh.read()


def create_app(config=None):
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.environ.get("RAGQA_SECRET_KEY", "dev-only-change-me"),
        DB_PATH=os.environ.get("RAGQA_DB", "ragqa.db"),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        MAX_CONTENT_LENGTH=MAX_UPLOAD + 65536,
    )
    app.config.update(config or {})
    store = Store(app.config["DB_PATH"])
    app.extensions["store"] = store
    seed_demo(store)

    def csrf_token():
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        return session["csrf"]

    @app.before_request
    def load_user():
        g.user = store.user_by_id(session["user_id"]) if session.get("user_id") else None
        if request.method == "POST":
            if request.is_json:
                sent = (request.get_json(silent=True) or {}).get("csrf_token", "")
            else:
                sent = request.form.get("csrf_token", "")
            if not session.get("csrf") or not secrets.compare_digest(sent, session["csrf"]):
                abort(400, "Invalid CSRF token.")

    @app.context_processor
    def helpers():
        return {"csrf_token": csrf_token, "user": g.get("user"), "tagline": TAGLINE}

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if not g.user:
                return redirect(url_for("login"))
            return view(*args, **kwargs)
        return wrapped

    def own_document(document_id):
        row = store.document_for_user(document_id, g.user["id"])
        if row is None:
            abort(404)
        return row

    def add_document(user_id, name, source, text):
        chunks = engine.chunk_text(text)
        return store.create_document(
            user_id, name, source, text, engine.word_count(text), chunks)

    def run_ask(user_id, question):
        result = engine.answer_question(question, store.all_chunks_for_user(user_id))
        qid = store.create_question(
            user_id, question, result["answer"], result["citations"], result["found"])
        return qid, result

    # -- auth ----------------------------------------------------------
    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            user = store.user_by_email(request.form.get("email", "").strip())
            if user and check_password(request.form.get("password", ""), user["password_hash"]):
                session.clear()
                session["user_id"] = user["id"]
                return redirect(url_for("dashboard"))
            flash("Email or password did not match.", "error")
        return render_template("auth.html", mode="login")

    @app.route("/signup", methods=["GET", "POST"])
    def signup():
        if request.method == "POST":
            email = request.form.get("email", "").strip()
            password = request.form.get("password", "")
            if not EMAIL_RE.match(email):
                flash("Enter a valid email address.", "error")
            elif len(password) < 8:
                flash("Password needs at least 8 characters.", "error")
            else:
                user_id = store.create_user(email, password)
                if user_id is None:
                    flash("That email already has an account. Log in instead.", "error")
                else:
                    session.clear()
                    session["user_id"] = user_id
                    return redirect(url_for("dashboard"))
        return render_template("auth.html", mode="signup")

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.route("/healthz")
    def healthz():
        try:
            store.ping()
        except Exception:
            return {"ok": False}, 503
        return {"ok": True}

    # -- dashboard -------------------------------------------------------
    @app.route("/")
    @login_required
    def dashboard():
        docs = store.documents_for_user(g.user["id"])
        chart = engine.render_bar_svg(
            [(d["name"], d["chunk_count"]) for d in docs[:8]])
        return render_template(
            "dashboard.html", stats=store.stats_for_user(g.user["id"]),
            documents=docs[:5],
            questions=store.questions_for_user(g.user["id"], limit=5),
            chart_svg=chart)

    # -- documents -------------------------------------------------------
    @app.route("/documents")
    @login_required
    def documents():
        return render_template(
            "documents.html", documents=store.documents_for_user(g.user["id"]))

    @app.route("/documents/new", methods=["GET", "POST"])
    @login_required
    def new_document():
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            sample_key = request.form.get("sample", "")
            text, source = "", "paste"
            upload = request.files.get("file")
            if sample_key in SAMPLES:
                text, source = load_sample(sample_key), "sample"
                name = name or SAMPLES[sample_key][0]
            elif upload and upload.filename:
                if not upload.filename.lower().endswith((".txt", ".md")):
                    flash("Upload a .txt or .md file.", "error")
                    return render_template("document_new.html", samples=SAMPLES)
                raw = upload.read()
                if len(raw) > MAX_UPLOAD:
                    flash("File is over the 5 MB limit.", "error")
                    return render_template("document_new.html", samples=SAMPLES)
                try:
                    text = raw.decode("utf-8-sig")
                except UnicodeDecodeError:
                    flash("That file is not readable as UTF-8 text.", "error")
                    return render_template("document_new.html", samples=SAMPLES)
                source = "upload"
                name = name or os.path.splitext(os.path.basename(upload.filename))[0]
            else:
                text = request.form.get("text", "")
            text = (text or "").strip()
            if not text:
                flash("Upload a file, paste text, or pick a sample document.", "error")
            else:
                doc_id = add_document(g.user["id"], name or "Untitled document", source, text)
                flash("Document added and indexed.")
                return redirect(url_for("document_detail", document_id=doc_id))
        return render_template("document_new.html", samples=SAMPLES)

    @app.route("/documents/<int:document_id>")
    @login_required
    def document_detail(document_id):
        return render_template("document_detail.html", document=own_document(document_id))

    @app.route("/documents/<int:document_id>/delete", methods=["POST"])
    @login_required
    def delete_document(document_id):
        if not store.delete_document(document_id, g.user["id"]):
            abort(404)
        flash("Document deleted.")
        return redirect(url_for("documents"))

    # -- ask -------------------------------------------------------------
    @app.route("/ask", methods=["GET", "POST"])
    @login_required
    def ask():
        result, question = None, ""
        if request.method == "POST":
            question = request.form.get("question", "").strip()
            if not question:
                flash("Type a question first.", "error")
            else:
                _, result = run_ask(g.user["id"], question)
        return render_template("ask.html", result=result, question=question)

    @app.route("/api/ask", methods=["POST"])
    @login_required
    def api_ask():
        payload = request.get_json(silent=True) or {}
        question = (payload.get("question") or "").strip()
        if not question:
            return jsonify({"error": "question is required"}), 400
        _, result = run_ask(g.user["id"], question)
        return jsonify({
            "question": question, "found": result["found"],
            "answer": result["answer"], "citations": result["citations"],
        })

    # -- history -----------------------------------------------------------
    @app.route("/history")
    @login_required
    def history():
        return render_template(
            "history.html", questions=store.questions_for_user(g.user["id"]))

    @app.route("/history/<int:question_id>")
    @login_required
    def history_detail(question_id):
        row = store.question_for_user(question_id, g.user["id"])
        if row is None:
            abort(404)
        return render_template("history_detail.html", item=row)

    return app


def seed_demo(store):
    if store.user_by_email(DEMO_EMAIL):
        return
    user_id = store.create_user(DEMO_EMAIL, DEMO_PASSWORD)
    for key, (name, _) in SAMPLES.items():
        text = load_sample(key)
        chunks = engine.chunk_text(text)
        store.create_document(user_id, name, "sample", text,
                              engine.word_count(text), chunks)
    chunks = store.all_chunks_for_user(user_id)
    for question in SEED_QUESTIONS:
        result = engine.answer_question(question, chunks)
        store.create_question(user_id, question, result["answer"],
                              result["citations"], result["found"])


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", "5009")))
