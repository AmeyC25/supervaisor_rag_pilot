from __future__ import annotations

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .core.lifecycle import lifespan
from .routes.logs import router as logs_router
from .routes.sessions import router as sessions_router
from .routes.voice import router as voice_router

load_dotenv()

app = FastAPI(title="Store Agent", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(sessions_router)
app.include_router(logs_router)
app.include_router(voice_router)
