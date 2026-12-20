# Credit Card Fraud Detection: End-to-End Big Data Pipeline

Spark SQL, Spark Structured Streaming, Spark ML and Apache Airflow, packaged with Docker.

## Dataset
Kaggle: *Credit Card Transactions Fraud Detection Dataset* (simulated transactions, `fraudTrain.csv` and `fraudTest.csv`).
- Training file: about 1.3M transactions, of which 7,506 are fraud (about 0.6%), so the classes are highly imbalanced.
- Main columns: transaction time, amount, merchant category, customer and merchant coordinates, customer date of birth, city population, and the label `is_fraud`.

## Pipeline

    check_data -> batch_cleaning -> train_model -> tune_threshold -> streaming_inference -> alerts_report

| Task | Script | What it does |
|---|---|---|
| 1. Batch (Spark SQL) | `src/batch_job.py` | Cleans the data, builds features (hour, day of week, age, distance customer-merchant), answers business questions (fraud rate by category, hour and state), writes Parquet to `data/processed/transactions` |
| 3. ML (Spark ML) | `src/train_model.py`, `src/tune_threshold.py` | Random Forest in an ML Pipeline with class weights for the imbalance; evaluated with AUC-PR, recall and precision; the alert threshold is tuned and saved in `models/threshold.txt` |
| 2. Streaming | `src/producer.py`, `src/streaming_job.py` | The producer drops small CSV files into `data/stream_in` to simulate live transactions; Structured Streaming scores each micro-batch with the saved model, raises fraud alerts and computes 30-second window statistics |
| 4. Orchestration (Airflow) | `dags/fraud_pipeline_dag.py` | Runs all the steps in order with retries and timeouts, scheduled daily |
| Report | `src/report.py` | Summarizes the alerts produced by the streaming job |

The output of each step feeds the next one: Parquet -> model -> threshold -> streaming alerts -> report.

## Results
- Test set: AUC-ROC about 0.986 and AUC-PR about 0.69.
- With the tuned threshold (0.85): precision about 0.72, recall about 0.69, F1 about 0.70.
- Raising the threshold removes false alarms but lets more fraud through; the threshold was chosen by best F1.

## How to run
Requirements: Docker Desktop (with WSL 2 on Windows) and Git.

1. Clone the repository and enter it.
2. Download the dataset from Kaggle and put `fraudTrain.csv` and `fraudTest.csv` in `data/raw/`.
3. Create the environment file and start the container:

        echo "AIRFLOW_UID=$(id -u)" > .env
        docker compose up -d --build

4. Get the Airflow password (user `admin`):

        docker compose exec airflow cat /opt/airflow/standalone_admin_password.txt

5. Open Airflow at http://localhost:8081, enable the `fraud_pipeline` DAG and trigger it. Or from the terminal:

        docker compose exec airflow airflow dags unpause fraud_pipeline
        docker compose exec airflow airflow dags trigger fraud_pipeline

6. While a Spark job is running, the Spark UI is at http://localhost:4040.

Running a step manually:

    docker compose exec airflow python src/batch_job.py
    docker compose exec airflow python src/train_model.py
    docker compose exec airflow python src/tune_threshold.py

## Project structure

    dags/      Airflow DAG
    src/       Spark jobs (batch, ML, streaming, report)
    data/      raw data, processed Parquet, stream folders (not committed)
    models/    saved model and threshold (not committed)
    Dockerfile, docker-compose.yml

## Team
- mohamed
- samir
- morsi
