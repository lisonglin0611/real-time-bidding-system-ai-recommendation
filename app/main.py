"""
AI Bid Recommendation Service.

A small, independently-deployable microservice that computes a
suggested next bid for an auction. Kept separate from the main Java
backend so it can be iterated on, scaled, and (eventually) swapped for
a trained ML model without touching the core transactional system.
"""

import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import RecommendationRequest, RecommendationResponse
from . import model, llm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("recommendation.main")

app = FastAPI(
    title="Bid Recommendation Service",
    description="Suggests a competitive next bid based on auction bidding patterns.",
    version="1.0.0",
)

# Allow the Java backend (and, for local debugging, the browser) to call this service.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/recommend", response_model=RecommendationResponse)
def recommend(request: RecommendationRequest):
    if request.end_time <= request.start_time:
        raise HTTPException(status_code=400, detail="end_time must be after start_time")

    try:
        result = model.generate_recommendation(
            starting_price=request.starting_price,
            current_highest_bid=request.current_highest_bid,
            start_time=request.start_time,
            end_time=request.end_time,
            now=request.now,
            bid_history=request.bid_history,
        )
    except Exception as e:
        logger.exception("Failed to generate recommendation")
        raise HTTPException(status_code=500, detail=f"Recommendation generation failed: {e}")

    result["rationale"] = llm.enhance_rationale(
        features=result["features"],
        recommended_bid=result["recommended_bid"],
        win_probability=result["win_probability"],
        fallback=result["rationale"],
    )

    return RecommendationResponse(auction_id=request.auction_id, **result)
