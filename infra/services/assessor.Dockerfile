FROM python:3.11-slim
RUN pip install --no-cache-dir confluent-kafka onnxruntime==1.23.2 tokenizers==0.23.3 numpy requests
WORKDIR /app
COPY src/liveclaim/__init__.py src/liveclaim/embed.py src/liveclaim/legal.py src/liveclaim/precedents.py src/liveclaim/t4.py src/liveclaim/
COPY src/liveclaim/services/__init__.py src/liveclaim/services/assessor.py src/liveclaim/services/
COPY legal/sources.json legal/
COPY legal/text legal/text
ENV PYTHONPATH=/app/src
CMD ["python", "-m", "liveclaim.services.assessor"]
