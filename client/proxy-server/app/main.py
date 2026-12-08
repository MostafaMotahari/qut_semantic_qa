from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from tortoise import Tortoise

from app.database import TORTOISE_ORM
from app.router_admin import router as admin_router
from app.router_proxy import router as proxy_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("llm_proxy")


async def _ensure_schema_columns() -> None:
    """Safely add new columns to existing PostgreSQL/SQLite databases without Aerich."""
    conn = Tortoise.get_connection("default")
    statements = [
        "ALTER TABLE provider_sections ADD COLUMN IF NOT EXISTS proxy_urls TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE provider_sections ADD COLUMN IF NOT EXISTS tpm_limit INT NOT NULL DEFAULT 0",
        "ALTER TABLE provider_sections ADD COLUMN IF NOT EXISTS rpm_limit INT NOT NULL DEFAULT 0",
        "ALTER TABLE provider_sections ADD COLUMN IF NOT EXISTS cooldown_seconds INT NOT NULL DEFAULT 60",
        "ALTER TABLE proxy_logs ADD COLUMN IF NOT EXISTS key_hint VARCHAR(32)",
        "ALTER TABLE proxy_logs ADD COLUMN IF NOT EXISTS proxy_hint VARCHAR(128)",
    ]
    for stmt in statements:
        try:
            await conn.execute_script(stmt)
        except Exception:
            # Older SQLite builds do not support IF NOT EXISTS on ADD COLUMN; ignore if already present
            try:
                fallback_stmt = stmt.replace(" IF NOT EXISTS", "")
                await conn.execute_script(fallback_stmt)
            except Exception:
                pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize Tortoise ORM connection and database tables on startup."""
    logger.info("Initializing Tortoise ORM and database tables...")
    try:
        await Tortoise.init(config=TORTOISE_ORM, _enable_global_fallback=True)
        await Tortoise.generate_schemas()
        await _ensure_schema_columns()
        logger.info("Tortoise ORM connected and schemas verified.")
    except Exception as e:
        logger.error(f"Error initializing Tortoise ORM: {e}", exc_info=True)
    yield
    logger.info("Closing Tortoise ORM database connections...")
    await Tortoise.close_connections()
    logger.info("Tortoise ORM connections closed.")


app = FastAPI(
    title="LLM Proxy Server",
    description="OpenAI-compatible LLM proxy with multi-key rotation, 429 TPM/RPD cooldowns, and PostgreSQL audit logging via Tortoise ORM.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS Middleware (allows frontend dashboard to query freely)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routers
app.include_router(proxy_router)
app.include_router(admin_router)

# Locations where proxy.html may be located
POSSIBLE_FRONTEND_PATHS = [
    Path(__file__).resolve().parent / "static" / "proxy.html",
    Path("/app/frontend/proxy.html"),
    Path(__file__).resolve().parent.parent.parent / "frontend" / "proxy.html",
]


def find_frontend_file() -> Path | None:
    for p in POSSIBLE_FRONTEND_PATHS:
        if p.is_file():
            return p
    return None


@app.get("/", response_class=HTMLResponse)
@app.get("/proxy", response_class=HTMLResponse)
@app.get("/proxy/", response_class=HTMLResponse)
async def serve_dashboard():
    """Serve the single-file HTML management dashboard."""
    html_file = find_frontend_file()
    if html_file:
        return FileResponse(html_file, media_type="text/html")

    return HTMLResponse(
        content="""<!DOCTYPE html>
        <html>
        <head><title>LLM Proxy</title><meta charset="utf-8"></head>
        <body style="background:#0f1117;color:#e4e4e7;font-family:sans-serif;padding:40px;text-align:center;">
            <h2>LLM Proxy Server</h2>
            <p>Proxy backend is running. Frontend UI file was not found.</p>
            <p><a href="/api/health" style="color:#6366f1;">Check /api/health</a> | <a href="/v1/models" style="color:#6366f1;">Check /v1/models</a></p>
        </body>
        </html>
        """,
        status_code=200,
    )


@app.get("/health")
async def health():
    """Simple healthcheck endpoint."""
    return JSONResponse(content={"status": "ok", "service": "llm-proxy"})
