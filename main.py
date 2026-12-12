"""
Movie Recommendation API
-------------------------
FastAPI backend that talks to OpenRouter's free-tier LLMs to generate
movie recommendations based on user preferences.

Run:
    uvicorn main:app --reload

Env:
    OPENROUTER_API_KEY=sk-or-v1-xxxxxxxx
"""

import os
import time
import logging
from typing import Optional
from uuid import uuid4

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from modules.prompts import build_system_prompt
from modules.reranker import RerankingError, rerank_documents
from modules.retriever import MovieRetrievalError, retrieve_movie_documents

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("movie-recs")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

if not OPENROUTER_API_KEY:
    logger.warning("OPENROUTER_API_KEY not set — set it in your environment or a .env file.")

app = FastAPI(title="Movie Recommendation API", version="1.0.0")

CORS_ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://localhost",
    "http://localhost:4200",
    "http://127.0.0.1",
    "49.43.25.62",
    "http://49.43.25.62",
    "https://49.43.25.62",
    "https://ymoviesdb.vercel.app",
    "https://moviesdb.yasv.win",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.rstrip("/") for origin in CORS_ALLOWED_ORIGINS],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# ---------------------------------------------------------------------------
# In-memory cache for the "best free model" so we don't hit /models on every
# request. Refreshed every CACHE_TTL seconds.
# ---------------------------------------------------------------------------
_model_cache = {"model_id": None, "fetched_at": 0}
CACHE_TTL = 60 * 30  # 30 minutes


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class RecommendRequest(BaseModel):
    favorite_movies: list[str] = Field(default_factory=list, description="Movies the user likes")
    genres: list[str] = Field(default_factory=list, description="Preferred genres")
    mood: Optional[str] = Field(None, description="e.g. 'something light', 'mind-bending', 'feel-good'")
    language: Optional[str] = Field(None, description="Preferred language/industry, e.g. Hindi, Korean")
    exclude: list[str] = Field(default_factory=list, description="Movies to avoid recommending")
    count: int = Field(5, ge=1, le=10, description="How many recommendations to return")


class Recommendation(BaseModel):
    title: str
    year: Optional[str] = None
    genre: Optional[str] = None
    reason: str


class RecommendResponse(BaseModel):
    model_used: str
    recommendations: list[Recommendation]
    raw_text: Optional[str] = None  # fallback if JSON parsing fails


# ---------------------------------------------------------------------------
# OpenRouter helpers
# ---------------------------------------------------------------------------


def build_user_prompt(req: RecommendRequest) -> str:
    parts = []
    if req.favorite_movies:
        parts.append(f"Favorite movies: {', '.join(req.favorite_movies)}")
    if req.genres:
        parts.append(f"Preferred genres: {', '.join(req.genres)}")
    if req.mood:
        parts.append(f"Mood/vibe: {req.mood}")
    if req.language:
        parts.append(f"Preferred language/industry: {req.language}")
    if req.exclude:
        parts.append(f"Do NOT recommend: {', '.join(req.exclude)}")
    parts.append(f"Give exactly {req.count} recommendations.")
    return "\n".join(parts) if parts else "Recommend 5 well-loved movies across genres."


def is_reranking_enabled() -> bool:
    value = os.getenv("ENABLE_RERANKING", "false").strip().lower()
    if value not in {"true", "false"}:
        raise HTTPException(
            status_code=500,
            detail="ENABLE_RERANKING must be either 'true' or 'false'.",
        )
    return value == "true"


async def call_openrouter(model_id: str, system_prompt: str, user_prompt: str) -> str:
    if not OPENROUTER_API_KEY:
        raise HTTPException(status_code=500, detail="OPENROUTER_API_KEY is not configured on the server.")

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        # Optional but recommended by OpenRouter for analytics/rate-limit tiers
        "HTTP-Referer": "https://www.yasv.win",
        "X-Title": "Movie Recommendation API",
    }
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.8,
        "reasoning": {"enabled": False},  # disable reasoning to reduce token usage and cost
    }

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(f"{OPENROUTER_BASE_URL}/chat/completions", headers=headers, json=payload)

    if resp.status_code != 200:
        logger.error(f"OpenRouter error {resp.status_code}: {resp.text}")
        raise HTTPException(status_code=502, detail=f"OpenRouter request failed: {resp.text}")

    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        raise HTTPException(status_code=502, detail="Unexpected response shape from OpenRouter.")


def parse_recommendations(raw: str) -> Optional[list[Recommendation]]:
    import json
    import re

    # Strip accidental markdown fences if the model ignores instructions
    cleaned = re.sub(r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        items = json.loads(cleaned)
        return [Recommendation(**item) for item in items]
    except Exception as e:
        logger.warning(f"Failed to parse model output as JSON: {e}")
        return None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/recommend", response_model=RecommendResponse)
async def recommend(req: RecommendRequest):
    request_id = uuid4().hex[:8]
    model_id = 'nvidia/nemotron-3.5-lightning:free'
    user_prompt = build_user_prompt(req)
    logger.info(
        "[%s] Recommendation request received (requested_count=%d).",
        request_id,
        req.count,
    )
    reranking_enabled = is_reranking_enabled()
    logger.info(
        "[%s] Document reranking is %s.",
        request_id,
        "enabled" if reranking_enabled else "disabled",
    )

    logger.info("[%s] Fetching candidate movie documents.", request_id)
    try:
        candidate_documents = await retrieve_movie_documents(user_prompt)
    except MovieRetrievalError as exc:
        logger.error("[%s] Movie retrieval failed: %s", request_id, exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    logger.info(
        "[%s] Fetched %d candidate movie documents.",
        request_id,
        len(candidate_documents),
    )

    if reranking_enabled:
        if candidate_documents:
            logger.info(
                "[%s] Sending %d candidate documents for reranking.",
                request_id,
                len(candidate_documents),
            )
        else:
            logger.info("[%s] No candidates found; skipping reranking.", request_id)
        try:
            reranked_documents = await rerank_documents(
                user_prompt,
                candidate_documents,
                model_id=model_id,
            )
        except RerankingError as exc:
            logger.error("[%s] Document reranking failed: %s", request_id, exc)
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        logger.info(
            "[%s] Reranking complete; got %d ranked documents.",
            request_id,
            len(reranked_documents),
        )
    else:
        reranked_documents = candidate_documents
        logger.info(
            "[%s] Reranking disabled; using %d documents in retrieval order.",
            request_id,
            len(reranked_documents),
        )

    logger.info("[%s] Building the final prompt with ranked document context.", request_id)
    system_prompt = build_system_prompt(reranked_documents)
    logger.info("[%s] Calling the recommendation model.", request_id)
    raw_output = await call_openrouter(model_id, system_prompt, user_prompt)
    logger.info("[%s] Recommendation model returned output; parsing response.", request_id)
    recommendations = parse_recommendations(raw_output)

    if recommendations is None:
        logger.warning(
            "[%s] Recommendation output was not valid JSON; returning raw output.",
            request_id,
        )
        return RecommendResponse(model_used=model_id, recommendations=[], raw_text=raw_output)

    logger.info(
        "[%s] Sending recommendation response to client (count=%d).",
        request_id,
        len(recommendations),
    )
    return RecommendResponse(model_used=model_id, recommendations=recommendations)