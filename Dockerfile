FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 RAGQA_DB=/data/ragqa.db PORT=5009
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py engine.py store.py ./
COPY data ./data
COPY templates ./templates
COPY static ./static

RUN useradd --create-home app && mkdir -p /data && chown app /data
USER app

EXPOSE 5009
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5009/healthz', timeout=4)"
CMD ["gunicorn", "--bind", "0.0.0.0:5009", "--workers", "2", "--timeout", "30", "app:create_app()"]
