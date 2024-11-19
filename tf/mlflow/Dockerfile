FROM python:3.9-slim


WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

ENTRYPOINT ["mlflow", "server", "--host", "0.0.0.0", "--port", "8080", "--serve-artifacts"]

EXPOSE 8080
