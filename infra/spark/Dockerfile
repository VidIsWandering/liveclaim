# Spark with the Python libraries that Pandas UDFs and the embedded models need.
FROM apache/spark:4.1.3-python3
USER root
RUN pip3 install --no-cache-dir pandas pyarrow numpy requests onnxruntime tokenizers
