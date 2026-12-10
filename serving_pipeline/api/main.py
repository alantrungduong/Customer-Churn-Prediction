"""
FastAPI main application
"""
import logging
import os
import sys
import time
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import make_asgi_app

# The service root (load_model.py, pre_processing.py, ...) must be importable
# before the routers are imported, whatever the working directory is.
_SERVICE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SERVICE_ROOT not in sys.path:
    sys.path.insert(0, _SERVICE_ROOT)

load_dotenv()

from load_model import ModelNotReadyError, get_model_adapter  # noqa: E402
from metrics import HTTP_LATENCY, HTTP_REQUESTS  # noqa: E402
from routers import health, monitor, predict  # noqa: E402

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


async def prometheus_middleware(request: Request, call_next):
    """Track HTTP request count and latency for every endpoint."""
    start = time.perf_counter()
    response: Response = await call_next(request)
    duration = time.perf_counter() - start

    path = request.url.path
    HTTP_REQUESTS.labels(
        method=request.method,
        path=path,
        status_code=response.status_code,
    ).inc()
    HTTP_LATENCY.labels(method=request.method, path=path).observe(duration)
    return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown"""
    # Startup
    logger.info("Starting Customer Churn Prediction API...")
    if os.getenv("CURRENT_DATA_PATH"):
        logger.warning("CURRENT_DATA_PATH is no longer used; set PRODUCTION_LOG_PATH instead")
    # Try to load the model eagerly. A failure does not stop the process:
    # /health/ready reports 503 with the reason and retries the load.
    try:
        adapter = get_model_adapter()
        logger.info(f"Model loaded: source={adapter.source} version={adapter.version}")
    except ModelNotReadyError as exc:
        logger.error(f"Model not loaded at startup: {exc}")
    yield
    # Shutdown
    logger.info("Shutting down API...")


# Create FastAPI app
app = FastAPI(
    title="Customer Churn Prediction API",
    description="ML API for predicting customer churn (churn_v2 ModelBundle, MLflow pyfunc fallback)",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus middleware (runs after CORS)
app.middleware("http")(prometheus_middleware)

# Expose /metrics endpoint (scraped by Prometheus)
app.mount("/metrics", make_asgi_app())

# Include routers
app.include_router(predict.router)
app.include_router(health.router)
app.include_router(monitor.router)


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Customer Churn Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "ready": "/health/ready",
    }