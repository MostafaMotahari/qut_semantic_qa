from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from app.database import engine
from app.models import Base
from app.router_admin import router as admin_router
from app.router_proxy import router as proxy_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("llm_proxy")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database tables on application startup."""
    logger.info("Initializing LLM Proxy database tables...")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Database tables initialized successfully.")
    except Exception as e:
        logger.error(f"Error initializing database tables: {e}", exc_info=True)
    yield
    logger.info("Closing LLM Proxy database engine...")
    await engine.dispose()
    logger.info("Database engine closed.")


app = FastAPI(
    title="LLM Proxy Server",
    description="OpenAI-compatible LLM proxy with provider section rotation, fixed retry, and PostgreSQL audit logging.",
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
