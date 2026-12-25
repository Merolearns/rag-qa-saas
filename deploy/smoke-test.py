"""End-to-end smoke test for a deployed rag-qa-saas.

Usage: python3 deploy/smoke-test.py [base_url]   (default http://127.0.0.1:5009)
Checks health, signup, demo login, and that asking a question about a
bundled sample returns a cited extractive answer.
"""

import http.cookiejar
import re
import sys
import time
import urllib.parse
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5009").rstrip("/")
opener = urllib.request.build_opener(
    urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))


def get(path):
    with opener.open(BASE + path, timeout=10) as resp:
        return resp.status, resp.read().decode()


def csrf(html):
    return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)


def post(path, data):
    body = urllib.parse.urlencode(data).encode()
    with opener.open(BASE + path, data=body, timeout=10) as resp:
        return resp.status, resp.read().decode()


status, body = get("/healthz")
assert status == 200 and '"ok"' in body, body
print("healthz ok")

email = f"smoke-{int(time.time())}@example.com"
status, body = get("/signup")
_, dashboard = post("/signup", {
    "email": email, "password": "smoke-pass-123", "csrf_token": csrf(body)})
assert "documents" in dashboard
print("signup ok")

status, body = get("/documents/new")
_, detail = post("/documents/new", {"sample": "http-caching", "csrf_token": csrf(body)})
assert "Chunks" in detail, detail[:400]
assert "HTTP Caching" in detail
print("sample load + chunks ok")

status, body = get("/ask")
_, answer = post("/ask", {
    "question": "What does the no-cache directive actually mean?",
    "csrf_token": csrf(body)})
assert "no-cache" in answer.lower()
assert "Sources" in answer
print("ask flow ok")

opener2 = urllib.request.build_opener(
    urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
with opener2.open(BASE + "/login", timeout=10) as resp:
    login_page = resp.read().decode()
data = urllib.parse.urlencode({
    "email": "demo@ragqa.local", "password": "demo-password-123",
    "csrf_token": csrf(login_page)}).encode()
with opener2.open(BASE + "/login", data=data, timeout=10) as resp:
    dashboard = resp.read().decode()
assert "Remote Work Policy" in dashboard
print("demo login ok")
print("SMOKE OK")
