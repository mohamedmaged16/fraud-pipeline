from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT = "/opt/airflow/project"

default_args = {
    "owner": "team",
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}

# تشغيل الـ streaming والـ producer مع بعض: الـ streaming يشتغل 150 ثانية في الخلفية،
# والـ producer يبعت 30 دفعة، وبعدها ننتظر الـ streaming يقفل لوحده.
STREAM_CMD = f"""
cd {PROJECT}
rm -rf data/stream_in data/stream_tmp data/checkpoints data/stream_out
mkdir -p data/stream_in data/stream_tmp
python src/streaming_job.py 150 > data/streaming.log 2>&1 &
STREAM_PID=$!
sleep 40
python src/producer.py 50 2 30
STATUS=0
wait $STREAM_PID || STATUS=$?
echo "---- streaming log (tail) ----"
tail -n 60 data/streaming.log
exit $STATUS
"""

with DAG(
    dag_id="fraud_pipeline",
    description="Credit card fraud: batch -> ML -> streaming -> report",
    start_date=datetime(2026, 12, 20),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["fraud", "spark"],
) as dag:

    check_data = BashOperator(
        task_id="check_data",
        bash_command=f"cd {PROJECT} && test -f data/raw/fraudTrain.csv && test -f data/raw/fraudTest.csv",
    )

    batch_cleaning = BashOperator(
        task_id="batch_cleaning",
        bash_command=f"cd {PROJECT} && python src/batch_job.py",
        execution_timeout=timedelta(minutes=20),
    )

    train_model = BashOperator(
        task_id="train_model",
        bash_command=f"cd {PROJECT} && python src/train_model.py",
        execution_timeout=timedelta(minutes=30),
    )

    tune_threshold = BashOperator(
        task_id="tune_threshold",
        bash_command=f"cd {PROJECT} && python src/tune_threshold.py",
        execution_timeout=timedelta(minutes=20),
    )

    streaming_inference = BashOperator(
        task_id="streaming_inference",
        bash_command=STREAM_CMD,
        execution_timeout=timedelta(minutes=10),
    )

    alerts_report = BashOperator(
        task_id="alerts_report",
        bash_command=f"cd {PROJECT} && python src/report.py",
        execution_timeout=timedelta(minutes=10),
    )

    check_data >> batch_cleaning >> train_model >> tune_threshold >> streaming_inference >> alerts_report
