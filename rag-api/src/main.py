"""FastAPI application entry point for the Sports News RAG API.

Creates the FastAPI app with CORS middleware and includes the router
from ``routes.py``.  Run with: ``uvicorn main:app --host 0.0.0.0 --port 8000``
"""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from llm_client import generate
from routes import router

logger = logging.getLogger(__name__)


async def _warmup():
    logger.info("Pre-warming Ollama model...")
    await generate("warm up", "")
    logger.info("Ollama model warm-up complete.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    asyncio.create_task(_warmup())
    yield


app = FastAPI(title="Sports News RAG API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
