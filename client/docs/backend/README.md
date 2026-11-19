# Backend & Infrastructure Services

## Overview

The `client/backend/docker-compose.yaml` stack manages the core infrastructure and internal backend services. It owns the shared **`infra`** Docker network to which `tgbot` and `frontend` stacks connect.

Services managed in this stack:
1. **`postgres`** (pgvector/pgvector:pg18) — shared database cluster (`mydb`, `tgbot`, `taskiq_dashboard`)
2. **`redis`** (redis:7-alpine) — task queue broker, FSM state, and result cache
3. **`nginx`** (nginx:1.27-alpine) — public reverse proxy (HTTP Basic Auth for `/dashboard/`)
4. **`mizan-decider`** (llama.cpp server) — CPU-only decision model container
5. **`diba-embed`** (llama.cpp server) — CPU-only text embedding model container (OpenAI schema)
6. **`ibnsina-chat`** (llama.cpp server) — CPU-only chat model container (OpenAI schema)

---

## 1. Diba-Embed Model (`diba-embed`)

- **Model Card:** [Dibachain/Diba-Embed](https://huggingface.co/Dibachain/Diba-Embed)
- **Quantization:** `Q8_0` (`diba-embed-q8_0.gguf`, ~0.6 GB)
- **Runtime:** Official `ghcr.io/ggml-org/llama.cpp:server`
- **Execution Target:** 100% CPU (`-ngl 0`)
- **Embedding Vector Dimension:** **1024** (matches `VectorField(dimensions=1024)` in Postgres)
- **Pooling Mode:** Last token (`--pooling last`)
- **API Schema:** **Standard OpenAI Embeddings API** (`POST /v1/embeddings`)
- **Network Scope:** **Internal only** on the `infra` Docker network
- **Internal URL:** `http://diba-embed:8080/v1/embeddings`

### Calling the Embedding Model from Bot / Workers

Inside any container on the `infra` network:

```python
import aiohttp

# Standard OpenAI-compatible payload
payload = {
    "input": [
        "Instruct: Given a query, retrieve passages that answer it\nQuery: استاد فیروزی چطوره؟"
    ]
}

async with aiohttp.ClientSession() as session:
    async with session.post("http://diba-embed:8080/v1/embeddings", json=payload) as resp:
        data = await resp.json()
        embedding = data["data"][0]["embedding"]
        print(f"Got embedding vector of length: {len(embedding)}")  # 1024
```

> **Tip for Diba-Embed:** Prepend query strings with `Instruct: Given a query, retrieve passages that answer it\nQuery: <your text>` as recommended by Dibachain. Document passages should be embedded without instruction.

---

## 2. Mizan-v3-3B Decider Model (`mizan-decider`)

- **Model Card:** [Nimruz/Mizan-v3-3B](https://huggingface.co/Nimruz/Mizan-v3-3B)
- **Quantization:** `Q8_0` (8-bit calibrated GGUF, ~3.1 GB) from [Nimruz/Mizan-v3-3B-GGUF](https://huggingface.co/Nimruz/Mizan-v3-3B-GGUF)
- **Runtime:** Official `ghcr.io/ggml-org/llama.cpp:server`
- **Execution Target:** 100% CPU
- **Parallelism:** `--parallel 2` (minimal parallel, allows 2 concurrent decision slots without saturating CPU)
- **Batch / Microbatch:** `-b 8192 -ub 8192` (required: Mizan processes the entire record in a single forward pass)
- **Context Size:** `-c 8192`
- **CPU Stability Flags:** `--fit off --no-repack --no-mmap` (disables multi-variant tensor repacking and memory fitting to prevent graph reservation asserts on CPU)
- **Network Scope:** **Internal only** on the `infra` Docker network (not published to the public internet).
- **Internal URL:** `http://mizan-decider:8080/v1/systemone`

### Calling the Decider Model from Bot / Workers

Inside any container connected to `infra` (e.g. `tgbot-worker`), send an HTTP POST:

```python
import aiohttp

payload = {
    "state": {
        "user_query": "استاد فیروزی چطوره؟",
        "conversation": "پیام‌های گفتگو برای بررسی ارتباط..."
    },
    "questions": {
        "check": {
            "type": "choice",
            "instructions": "آیا گفتگو به پرسش کاربر مرتبط است؟",
            "criteria": {"yes": "بله", "no": "خیر"}
        }
    }
}

async with aiohttp.ClientSession() as session:
    async with session.post("http://mizan-decider:8080/v1/systemone", json=payload) as resp:
        data = await resp.json()
        print(data)
```

The weights file `mizan-v3-3b-Q8_0.gguf` is automatically downloaded on first boot and persisted in the named Docker volume `mizan_models`.

---

## 3. IbnSina-3B Chat Model (`ibnsina-chat`)

- **Model Card:** [ibnsina-llm/ibnsina-3b](https://huggingface.co/ibnsina-llm/ibnsina-3b)
- **Quantization:** `Q8_0` (`ibnsina-3b-Q8_0.gguf`, ~3.2 GB)
- **Runtime:** Official `ghcr.io/ggml-org/llama.cpp:server`
- **Execution Target:** 100% CPU
- **API Schema:** **Standard OpenAI Chat Completions API** (`POST /v1/chat/completions`)
- **Network Scope:**
  - **Internal Network (`infra`):** `http://ibnsina-chat:8080/v1/chat/completions` (or base `http://ibnsina-chat:8080/v1`)
  - **Local Host Access:** Bound to `127.0.0.1:8080` (accessible from host machine as `http://127.0.0.1:8080/v1`)
- **Volume:** Model cache persisted in `ibnsina_models` Docker volume

### Calling IbnSina from Bot / Workers (aiohttp)

```python
import aiohttp

payload = {
    "messages": [
        {"role": "system", "content": "شما یک دستیار هوشمند و راهنمای دانشگاهی هستید."},
        {"role": "user", "content": "سلام، می‌توانید درباره انتخاب واحد مرا راهنمایی کنید؟"}
    ],
    "temperature": 0.7,
    "max_tokens": 512,
}

async with aiohttp.ClientSession() as session:
    async with session.post("http://ibnsina-chat:8080/v1/chat/completions", json=payload) as resp:
        data = await resp.json()
        reply = data["choices"][0]["message"]["content"]
        print(reply)
```

### Calling IbnSina using the official OpenAI Python SDK

```python
from openai import OpenAI

# Direct from host:
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="no-key-required")

# From within Docker container on infra network:
# client = OpenAI(base_url="http://ibnsina-chat:8080/v1", api_key="no-key-required")

response = client.chat.completions.create(
    model="ibnsina-3b",
    messages=[
        {"role": "user", "content": "سلام"}
    ]
)
print(response.choices[0].message.content)
```

---

## 4. Nginx Reverse Proxy, Basic Auth & SSL

Nginx serves on ports `80:80` (HTTP) and `443:443` (HTTPS) as the public entry point.

| Path | Destination | Security |
|---|---|---|
| `/dashboard/` | `http://taskiq-dashboard:8000/` | **Protected with HTTP Basic Auth** |
| `/.well-known/acme-challenge/` | `/var/www/certbot` | ACME challenges for Let's Encrypt / Certbot |
| `/nginx-health` | internal 200 OK | Public (for health probes) |
| `/` | 404 (until backend API is deployed) | - |

### Default Credentials
- **Username:** `admin`
- **Password:** `admin`

### Changing the Dashboard Password
Generate a new htpasswd entry using `openssl` or `htpasswd` and update `client/backend/nginx/.htpasswd`:

```bash
# Using openssl:
HASH=$(openssl passwd -apr1 "YOUR_NEW_STRONG_PASSWORD")
echo "admin:${HASH}" > client/backend/nginx/.htpasswd

# Reload nginx without downtime:
docker compose -f client/backend/docker-compose.yaml exec nginx nginx -s reload
```

### Activating SSL in Future
The container already includes volume mounts for certificates:
- `./nginx/certs:/etc/nginx/certs:ro` (manual certificates `fullchain.pem` & `privkey.pem`)
- `./nginx/certbot/conf:/etc/letsencrypt:ro` (Certbot certificates)
- `./nginx/certbot/www:/var/www/certbot:ro` (ACME webroot challenges)

To enable SSL:
1. Obtain or place certificates in `client/backend/nginx/certs/` (or run certbot against `/.well-known/acme-challenge/`).
2. Open [`client/backend/nginx/nginx.conf`](../backend/nginx/nginx.conf) and uncomment the `server { listen 443 ssl http2; ... }` block.
3. Uncomment the HTTP to HTTPS redirect in the port 80 block if desired: `return 301 https://$host$request_uri;`
4. Reload Nginx: `docker compose exec nginx nginx -s reload`.

---

## 5. Local Host Access vs Public Internet

Postgres, Redis, and IbnSina-chat are bound exclusively to the server's loopback interface (`127.0.0.1`):
- `127.0.0.1:5432:5432` (Postgres)
- `127.0.0.1:6379:6379` (Redis)
- `127.0.0.1:8080:8080` (IbnSina-chat OpenAI endpoint)

This guarantees:
- Accessible directly on the server by local scripts or bot processes at `localhost:5432` / `localhost:6379`.
- Accessible by Docker containers on the internal `infra` bridge network (`postgres:5432` and `redis:6379`).
- **Completely blocked and invisible** from the public Internet.

---

## Quickstart

```bash
cd client/backend
docker compose up -d
```
