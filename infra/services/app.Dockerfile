# Sink, dashboard and the VLM client: the serving side, away from the AI dependencies.
FROM python:3.11-slim
RUN pip install --no-cache-dir "psycopg[binary]" confluent-kafka streamlit altair pandas requests
WORKDIR /app
COPY src/liveclaim/__init__.py src/liveclaim/__init__.py
COPY src/liveclaim/text.py src/liveclaim/
COPY src/liveclaim/services/__init__.py src/liveclaim/services/sink.py src/liveclaim/services/vlm.py \
     src/liveclaim/services/drafts.py src/liveclaim/services/
COPY src/liveclaim/dashboard src/liveclaim/dashboard
ENV PYTHONPATH=/app/src
