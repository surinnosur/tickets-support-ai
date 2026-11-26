FROM python:3.11-slim

WORKDIR /opt/case/backend

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/app ./app
COPY data /opt/case/data
COPY v1 /opt/case/v1

ENV REPO_ROOT=/opt/case
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
