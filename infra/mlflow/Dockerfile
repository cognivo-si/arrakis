FROM python:3.13-slim
RUN pip install --no-cache-dir mlflow==3.18.0 "psycopg[binary]==3.3.9" boto3==1.43.117
COPY init_buckets.py /opt/mlflow/init_buckets.py
