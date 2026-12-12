FROM python:3.11-slim

WORKDIR /mlflow

RUN pip install --no-cache-dir mlflow==2.22.0

RUN pip install --no-cache-dir sqlalchemy==2.0.40 alembic==1.15.2

EXPOSE 5000

ENTRYPOINT ["python", "-m", "mlflow"]
