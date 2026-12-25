from store import Store, check_password, hash_password


def make_store(tmp_path):
    return Store(str(tmp_path / "t.db"))


def test_password_hash_roundtrip():
    stored = hash_password("secret-pass")
    assert stored.startswith("pbkdf2$")
    assert check_password("secret-pass", stored)
    assert not check_password("wrong-pass", stored)
    assert not check_password("x", "garbage")


def test_create_user_duplicate(tmp_path):
    store = make_store(tmp_path)
    assert store.create_user("A@Example.com", "password123") is not None
    assert store.create_user("a@example.com", "password123") is None
    assert store.user_by_email("a@example.com") is not None


def test_document_isolation(tmp_path):
    store = make_store(tmp_path)
    u1 = store.create_user("one@example.com", "password123")
    u2 = store.create_user("two@example.com", "password123")
    doc_id = store.create_document(u1, "Doc", "paste", "hello world", 2, ["hello world"])
    assert store.document_for_user(doc_id, u1)["name"] == "Doc"
    assert store.document_for_user(doc_id, u2) is None
    assert store.delete_document(doc_id, u2) is False
    assert store.delete_document(doc_id, u1) is True


def test_chunks_and_stats(tmp_path):
    store = make_store(tmp_path)
    u1 = store.create_user("one@example.com", "password123")
    store.create_document(u1, "Doc", "paste", "a b c", 3, ["a b", "c"])
    chunks = store.all_chunks_for_user(u1)
    assert len(chunks) == 2 and chunks[0]["document_name"] == "Doc"
    stats = store.stats_for_user(u1)
    assert stats == {"documents": 1, "chunks": 2, "questions": 0}


def test_question_roundtrip(tmp_path):
    store = make_store(tmp_path)
    u1 = store.create_user("one@example.com", "password123")
    qid = store.create_question(u1, "Why?", "Because. [Doc \u00a71]",
                                [{"document_name": "Doc"}], True)
    row = store.question_for_user(qid, u1)
    assert row["found"] is True and row["citations"][0]["document_name"] == "Doc"
    assert store.question_for_user(qid, 999) is None
