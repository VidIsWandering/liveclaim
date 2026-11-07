# Airflow drives the stack's containers through the Docker socket: the Spark batch jobs run where Spark lives.
FROM docker:27-cli AS cli
FROM apache/airflow:2.10.5
COPY --from=cli /usr/local/bin/docker /usr/local/bin/docker
