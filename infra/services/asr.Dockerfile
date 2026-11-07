FROM python:3.11-slim
RUN pip install --no-cache-dir sherpa-onnx==1.13.8 sherpa-onnx-core==1.13.8 numpy soundfile fastapi uvicorn requests
WORKDIR /app
COPY src/liveclaim/__init__.py src/liveclaim/__init__.py
COPY src/liveclaim/services src/liveclaim/services
ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["uvicorn", "liveclaim.services.asr:app", "--host", "0.0.0.0", "--port", "8000"]
