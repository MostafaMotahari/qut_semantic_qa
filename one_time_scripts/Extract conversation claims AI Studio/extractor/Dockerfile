FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY models.py prompt_spec.py retrieval.py rate_limiter.py extract_claims_ai_studio.py ./

RUN mkdir -p /app/state

ENTRYPOINT ["python", "-u", "extract_claims_ai_studio.py"]
