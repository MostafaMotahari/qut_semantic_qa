FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY persian_entity_norm.py verifiers.py deduplicate_entities.py ./

ENTRYPOINT ["python", "-u", "deduplicate_entities.py"]
