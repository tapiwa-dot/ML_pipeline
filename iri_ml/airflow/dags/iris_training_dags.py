from airflow import DAG
from airflow.operators.python import PythonOperator 
from datetime import datetime
from pipelines.training_pipelines import run_training_pipeline

with DAG(
    dag_id = "iris_training_dag",
    schedule_interval = "@daily",
    start_date = datetime(2025, 1, 1),
    catchup = False,
    tags= ["ml", "iris"]
) as dag:
    
    train_task = PythonOperator(
        task_id = "train_iris_model",
        python_callable = run_training_pipeline
    )
    
train_task