FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home --uid 10001 aeris && mkdir /data && chown aeris:aeris /data
COPY pyproject.toml README.md ./
COPY aeris ./aeris
RUN pip install --no-cache-dir ".[api]"
USER aeris
ENV AERIS_DB=/data/runs.sqlite3 AERIS_POLICY_FILE=/data/active_policy.json PYTHONUNBUFFERED=1
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=2)"
CMD ["uvicorn","aeris.api:app","--host","0.0.0.0","--port","8080"]
