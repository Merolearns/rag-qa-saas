"""SQLite storage: users, documents (with chunks), and ask history."""

import hashlib
import json
import os
import secrets
import sqlite3
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    name TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'upload',
    text TEXT NOT NULL,
    word_count INTEGER NOT NULL DEFAULT 0,
    chunks TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    question TEXT NOT NULL,
    answer TEXT NOT NULL DEFAULT '',
    citations TEXT NOT NULL DEFAULT '[]',
    found INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
"""


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000)
    return f"pbkdf2${salt}${digest.hex()}"


def check_password(password, stored):
    try:
        _, salt, _ = stored.split("$", 2)
    except ValueError:
        return False
    return secrets.compare_digest(hash_password(password, salt), stored)


class Store:
    def __init__(self, path):
        self.path = path
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    # -- users ---------------------------------------------------------
    def create_user(self, email, password):
        try:
            cur = self._conn.execute(
                "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
                (email.lower(), hash_password(password), _now()))
            self._conn.commit()
            return cur.lastrowid
        except sqlite3.IntegrityError:
            return None

    def user_by_email(self, email):
        return self._conn.execute(
            "SELECT * FROM users WHERE email = ?", (email.lower(),)).fetchone()

    def user_by_id(self, user_id):
        return self._conn.execute(
            "SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()

    # -- documents -------------------------------------------------------
    def create_document(self, user_id, name, source, text, word_count, chunks):
        cur = self._conn.execute(
            "INSERT INTO documents (user_id, name, source, text, word_count, chunks, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, name, source, text, word_count, json.dumps(chunks), _now()))
        self._conn.commit()
        return cur.lastrowid

    def document_for_user(self, document_id, user_id):
        row = self._conn.execute(
            "SELECT * FROM documents WHERE id = ? AND user_id = ?",
            (document_id, user_id)).fetchone()
        return self._decode_document(row) if row else None

    def documents_for_user(self, user_id, limit=None):
        rows = self._conn.execute(
            "SELECT * FROM documents WHERE user_id = ? ORDER BY created_at DESC, id DESC",
            (user_id,)).fetchall()
        items = [self._decode_document(r) for r in rows]
        return items[:limit] if limit else items

    def delete_document(self, document_id, user_id):
        cur = self._conn.execute(
            "DELETE FROM documents WHERE id = ? AND user_id = ?", (document_id, user_id))
        self._conn.commit()
        return bool(cur.rowcount)

    @staticmethod
    def _decode_document(row):
        item = dict(row)
        item["chunks"] = json.loads(item["chunks"])
        item["chunk_count"] = len(item["chunks"])
        return item

    def all_chunks_for_user(self, user_id):
        out = []
        for doc in self.documents_for_user(user_id):
            for i, text in enumerate(doc["chunks"]):
                out.append({"document_id": doc["id"], "document_name": doc["name"],
                            "chunk_index": i, "text": text})
        return out

    # -- questions -------------------------------------------------------
    def create_question(self, user_id, question, answer, citations, found):
        cur = self._conn.execute(
            "INSERT INTO questions (user_id, question, answer, citations, found, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, question, answer, json.dumps(citations), 1 if found else 0, _now()))
        self._conn.commit()
        return cur.lastrowid

    def question_for_user(self, question_id, user_id):
        row = self._conn.execute(
            "SELECT * FROM questions WHERE id = ? AND user_id = ?",
            (question_id, user_id)).fetchone()
        return self._decode_question(row) if row else None

    def questions_for_user(self, user_id, limit=None):
        rows = self._conn.execute(
            "SELECT * FROM questions WHERE user_id = ? ORDER BY created_at DESC, id DESC",
            (user_id,)).fetchall()
        items = [self._decode_question(r) for r in rows]
        return items[:limit] if limit else items

    @staticmethod
    def _decode_question(row):
        item = dict(row)
        item["citations"] = json.loads(item["citations"])
        item["found"] = bool(item["found"])
        return item

    # -- dashboard -------------------------------------------------------
    def stats_for_user(self, user_id):
        docs = self.documents_for_user(user_id)
        return {
            "documents": len(docs),
            "chunks": sum(d["chunk_count"] for d in docs),
            "questions": len(self.questions_for_user(user_id)),
        }

    def ping(self):
        self._conn.execute("SELECT 1 FROM documents LIMIT 1").fetchone()
        return True
