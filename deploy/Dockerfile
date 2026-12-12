FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY geofinder ./geofinder

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[google]"

EXPOSE 8080

ENV PYTHONUNBUFFERED=1

CMD ["geofinder", "web", "--host", "0.0.0.0", "--port", "8080", "--base-path", "/geofinder", "--public-url", "https://geleus.io/geofinder", "--trust-proxy", "--plain"]
