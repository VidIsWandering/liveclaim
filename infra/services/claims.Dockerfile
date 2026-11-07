FROM python:3.11-slim
RUN pip install --no-cache-dir onnxruntime==1.23.2 tokenizers==0.23.3 numpy fastapi uvicorn
WORKDIR /app
COPY src/liveclaim/__init__.py src/liveclaim/t2.py src/liveclaim/text.py src/liveclaim/
COPY src/liveclaim/services/__init__.py src/liveclaim/services/claims.py src/liveclaim/services/
ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["uvicorn", "liveclaim.services.claims:app", "--host", "0.0.0.0", "--port", "8000"]
