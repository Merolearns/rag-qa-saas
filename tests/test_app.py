import io
import json
import re

import pytest

from app import create_app


@pytest.fixture()
def client(tmp_path):
    app = create_app({"DB_PATH": str(tmp_path / "test.db"), "SECRET_KEY": "test",
                      "TESTING": True})
    return app.test_client()


def csrf(client, path="/login"):
    html = client.get(path).get_data(as_text=True)
    return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)


def csrf_any(client):
    return csrf(client, "/")


def login(client, email="demo@ragqa.local", password="demo-password-123"):
    return client.post("/login", data={
        "email": email, "password": password, "csrf_token": csrf(client)})


def signup(client, email="new@example.com", password="password123"):
    return client.post("/signup", data={
        "email": email, "password": password, "csrf_token": csrf(client, "/signup")})


def first_id(client, path, pattern):
    html = client.get(path).get_data(as_text=True)
    return int(re.search(pattern, html).group(1))


def make_document(client, text=None, name="My doc"):
    text = text or ("Photosynthesis converts sunlight into sugar in plants. "
                    "Chlorophyll absorbs light in the leaves of the plant.")
    token = csrf(client, "/documents/new")
    resp = client.post("/documents/new", data={
        "name": name, "text": text, "sample": "", "csrf_token": token})
    assert resp.status_code == 302, resp.get_data(as_text=True)
    return int(resp.headers["Location"].rstrip("/").split("/")[-1])


def test_healthz(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200 and resp.get_json() == {"ok": True}


def test_dashboard_requires_login(client):
    resp = client.get("/")
    assert resp.status_code == 302 and "/login" in resp.headers["Location"]


def test_demo_login_seeded(client):
    assert login(client).status_code == 302
    html = client.get("/").get_data(as_text=True)
    assert "documents" in html and "Remote Work Policy" in html
    docs = client.get("/documents").get_data(as_text=True)
    for name in ("Remote Work Policy", "How Photosynthesis Works",
                 "HTTP Caching Explained", "Personal Finance Basics"):
        assert name in docs
    hist = client.get("/history").get_data(as_text=True)
    assert "work remotely" in hist


def test_auth_validation(client):
    assert "did not match" in login(client, password="nope-nope").get_data(as_text=True)
    assert "valid email" in signup(client, email="nope").get_data(as_text=True)
    assert "at least 8" in signup(client, password="short").get_data(as_text=True)
    assert "already has an account" in signup(
        client, email="demo@ragqa.local").get_data(as_text=True)


def test_csrf_required(client):
    assert client.post("/login", data={
        "email": "demo@ragqa.local", "password": "demo-password-123"}).status_code == 400
    login(client)
    assert client.post("/logout").status_code == 400


def test_paste_document_and_detail(client):
    login(client)
    doc_id = make_document(client)
    page = client.get(f"/documents/{doc_id}").get_data(as_text=True)
    assert "Chunks" in page and "Photosynthesis converts" in page
    assert "words" in page


def test_file_upload_flow(client):
    login(client)
    token = csrf(client, "/documents/new")
    resp = client.post("/documents/new", data={
        "csrf_token": token,
        "file": (io.BytesIO(b"# Notes\n\nCaching stores responses for reuse."), "notes.md"),
    }, content_type="multipart/form-data")
    assert resp.status_code == 302


def test_upload_errors(client):
    login(client)
    token = csrf(client, "/documents/new")
    resp = client.post("/documents/new", data={
        "csrf_token": token,
        "file": (io.BytesIO(b"a,b\n1,2\n"), "data.csv"),
    }, content_type="multipart/form-data")
    assert ".txt or .md" in resp.get_data(as_text=True)
    token = csrf(client, "/documents/new")
    resp = client.post("/documents/new", data={"csrf_token": token, "text": "  "})
    assert "Upload a file" in resp.get_data(as_text=True)


def test_sample_flow(client):
    login(client)
    token = csrf(client, "/documents/new")
    resp = client.post("/documents/new", data={"sample": "photosynthesis", "csrf_token": token})
    assert resp.status_code == 302
    page = client.get(resp.headers["Location"]).get_data(as_text=True)
    assert "How Photosynthesis Works" in page and "chloroplast" in page.lower()


def test_ask_flow_with_citations(client):
    login(client)
    resp = client.post("/ask", data={
        "question": "How many days per week can employees work remotely?",
        "csrf_token": csrf(client, "/ask")})
    assert resp.status_code == 200
    page = resp.get_data(as_text=True)
    assert "Answer" in page and "Sources" in page
    assert "Remote Work Policy" in page and "\u00a7" in page
    hist = client.get("/history").get_data(as_text=True)
    assert "work remotely" in hist


def test_ask_not_found(client):
    login(client)
    resp = client.post("/ask", data={
        "question": "What is the airspeed velocity of an unladen swallow?",
        "csrf_token": csrf(client, "/ask")})
    assert "Not in your documents" in resp.get_data(as_text=True)


def test_api_ask(client):
    login(client)
    token = csrf_any(client)
    resp = client.post("/api/ask", data=json.dumps({
        "question": "What does the no-cache directive actually mean?",
        "csrf_token": token}), content_type="application/json")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["found"] is True
    assert "no-cache" in data["answer"].lower()
    assert data["citations"] and data["citations"][0]["document_name"] == "HTTP Caching Explained"
    resp = client.post("/api/ask", data=json.dumps({
        "question": "", "csrf_token": token}), content_type="application/json")
    assert resp.status_code == 400
    resp = client.post("/api/ask", data=json.dumps({
        "question": "anything"}), content_type="application/json")
    assert resp.status_code == 400  # missing CSRF token in JSON body


def test_per_user_isolation(client):
    login(client)
    doc_id = first_id(client, "/documents", r"/documents/(\d+)")
    q_id = first_id(client, "/history", r"/history/(\d+)")
    client.post("/logout", data={"csrf_token": csrf_any(client)})
    signup(client, email="other@example.com")
    assert client.get(f"/documents/{doc_id}").status_code == 404
    assert client.get(f"/history/{q_id}").status_code == 404
    token = csrf_any(client)
    resp = client.post("/api/ask", data=json.dumps({
        "question": "How many days per week can employees work remotely?",
        "csrf_token": token}), content_type="application/json")
    # The other user has no documents, so nothing can be found.
    assert resp.get_json()["found"] is False


def test_history_detail(client):
    login(client)
    q_id = first_id(client, "/history", r"/history/(\d+)")
    page = client.get(f"/history/{q_id}").get_data(as_text=True)
    assert "Answer" in page or "Not in your documents" in page


def test_delete_document(client):
    login(client)
    doc_id = make_document(client)
    token = csrf(client, "/documents")
    resp = client.post(f"/documents/{doc_id}/delete", data={"csrf_token": token})
    assert resp.status_code == 302
    assert client.get(f"/documents/{doc_id}").status_code == 404


def test_dashboard_chart_svg(client):
    login(client)
    page = client.get("/").get_data(as_text=True)
    assert "<svg" in page and "Chunks per document" in page
