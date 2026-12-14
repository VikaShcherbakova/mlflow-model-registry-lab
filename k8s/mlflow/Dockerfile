FROM python:3.11-slim

WORKDIR /mlflow

RUN pip install --no-cache-dir mlflow==2.22.0

RUN pip install --no-cache-dir SQLAlchemy==2.0.40 alembic==1.15.2 scikit-learn==1.5.2 pandas==2.2.3 numpy==1.26.4

RUN pip check

RUN python -c "from sqlalchemy.pool import FallbackAsyncAdaptedQueuePool; from mlflow import MlflowClient; c = MlflowClient(tracking_uri='sqlite:////tmp/check.db', registry_uri='sqlite:////tmp/check.db'); c.search_experiments(); c.search_registered_models(); print('DATABASE OK')"

EXPOSE 5000

ENTRYPOINT ["python", "-m", "mlflow"]
