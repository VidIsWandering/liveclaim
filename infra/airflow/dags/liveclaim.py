"""LiveClaim orchestration (docs/04-he-thong.md §7).

lake_refresh     bronze to silver to gold, hourly
lake_maintenance compaction and cleanup of the Delta tables, daily
stack_health     every service answers, every 15 minutes

Streaming itself is not an Airflow job: a long-running query does not fit a scheduler's task model, so Airflow keeps
to the batch side and to watching the stack.
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

SPARK = ("docker exec liveclaim-spark-master /opt/spark/bin/spark-submit --master 'local[2]' "
         "--conf spark.ui.enabled=false /opt/liveclaim/apps/lake_batch.py")
DEFAULTS = {"retries": 1, "retry_delay": timedelta(minutes=2)}
START = datetime(2026, 11, 1)
SERVICES = {"asr": "http://asr:8000/health", "qdrant": "http://qdrant:6333/readyz", "dashboard": "http://dashboard:8501/_stcore/health",
            "namenode": "http://namenode:9870/", "spark": "http://spark-master:8080/"}

with DAG("lake_refresh", default_args=DEFAULTS, start_date=START, schedule="@hourly", catchup=False, max_active_runs=1,
         tags=["lake"]) as lake_refresh:
    BashOperator(task_id="silver", bash_command=f"{SPARK} silver") >> BashOperator(task_id="gold", bash_command=f"{SPARK} gold")

with DAG("lake_maintenance", default_args=DEFAULTS, start_date=START, schedule="@daily", catchup=False, max_active_runs=1,
         tags=["lake"]) as lake_maintenance:
    BashOperator(task_id="optimize_and_vacuum", bash_command=f"{SPARK} maintain")

with DAG("stack_health", default_args=DEFAULTS, start_date=START, schedule=timedelta(minutes=15), catchup=False,
         max_active_runs=1, tags=["ops"]) as stack_health:
    for name, url in SERVICES.items():
        BashOperator(task_id=name, bash_command=f"curl -fsS -m 10 -o /dev/null {url}")
