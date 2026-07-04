"""Pydantic request/response schemas for the bid recommendation API."""

from typing import List, Optional
from pydantic import BaseModel, Field


class BidHistoryItem(BaseModel):
    username: str
    amount: float
    timestamp: int  # epoch millis


class RecommendationRequest(BaseModel):
    auction_id: str
    starting_price: float
    current_highest_bid: float
    start_time: int  # epoch millis
    end_time: int    # epoch millis
    now: int         # epoch millis, passed explicitly so the service is easy to test
    bid_history: List[BidHistoryItem] = Field(default_factory=list)


class RecommendationResponse(BaseModel):
    auction_id: str
    recommended_bid: float
    min_safe_bid: float          # smallest bid that beats the current highest bid
    win_probability: float       # 0-1, estimated chance this bid wins the auction
    rationale: str
    features: dict                # exposes the underlying signals for transparency/debugging
