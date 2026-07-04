"""
Heuristic bid-recommendation model.

This is a transparent, feature-engineered scoring model rather than a
trained ML model -- there's no historical labeled dataset (e.g. "did
this bid win?") available for a from-scratch demo project. The features
below (bid velocity, time-decay urgency, average increment) are exactly
what you'd feed into a real regression/gradient-boosted model if
historical auction outcomes were available; swapping this module for a
trained model would not require changing the API contract.
"""

import math
from typing import List
from .schemas import BidHistoryItem


MS_PER_MINUTE = 60_000
DEFAULT_INCREMENT_RATIO = 0.05  # 5% of current highest bid, used when there's no bid history yet
MIN_INCREMENT = 1.0


def _average_increment(current_highest_bid: float, bid_history: List[BidHistoryItem]) -> float:
    if len(bid_history) < 2:
        return max(current_highest_bid * DEFAULT_INCREMENT_RATIO, MIN_INCREMENT)

    sorted_bids = sorted(bid_history, key=lambda b: b.timestamp)
    diffs = [
        sorted_bids[i].amount - sorted_bids[i - 1].amount
        for i in range(1, len(sorted_bids))
        if sorted_bids[i].amount > sorted_bids[i - 1].amount
    ]
    if not diffs:
        return max(current_highest_bid * DEFAULT_INCREMENT_RATIO, MIN_INCREMENT)

    return max(sum(diffs) / len(diffs), MIN_INCREMENT)


def _urgency_multiplier(remaining_ratio: float) -> float:
    """
    Bidding tends to accelerate as an auction nears its close
    ("sniping" behavior). This models that as a multiplier that grows
    from 1x (auction just started) to 3x (auction about to end).
    """
    remaining_ratio = min(max(remaining_ratio, 0.0), 1.0)
    return 1 + 2 * (1 - remaining_ratio) ** 2


def _win_probability(recommended_bid: float, projected_final_price: float) -> float:
    """
    Logistic function centered on recommended_bid == projected_final_price.
    Bidding well above the projection gives high win probability;
    bidding well below it gives low win probability.
    """
    denominator = max(projected_final_price, 0.01)
    ratio = recommended_bid / denominator
    probability = 1 / (1 + math.exp(-6 * (ratio - 1)))
    return round(min(max(probability, 0.02), 0.98), 3)


def generate_recommendation(
    starting_price: float,
    current_highest_bid: float,
    start_time: int,
    end_time: int,
    now: int,
    bid_history: List[BidHistoryItem],
) -> dict:
    duration_minutes = max((end_time - start_time) / MS_PER_MINUTE, 1.0)
    elapsed_minutes = max((now - start_time) / MS_PER_MINUTE, 0.001)
    remaining_minutes = max((end_time - now) / MS_PER_MINUTE, 0.001)
    remaining_ratio = max(min(remaining_minutes / duration_minutes, 1.0), 0.0)

    bid_count = len(bid_history)
    bid_velocity = bid_count / elapsed_minutes  # bids per minute so far

    avg_increment = _average_increment(current_highest_bid, bid_history)
    urgency = _urgency_multiplier(remaining_ratio)

    expected_remaining_bids = min(max(bid_velocity * remaining_minutes * urgency, 1.0), 20.0)
    projected_final_price = current_highest_bid + avg_increment * expected_remaining_bids

    recommended_bid = round(current_highest_bid + avg_increment * urgency, 2)
    min_safe_bid = round(current_highest_bid + max(avg_increment * 0.5, 0.01), 2)

    win_probability = _win_probability(recommended_bid, projected_final_price)

    features = {
        "bid_count": bid_count,
        "bid_velocity_per_minute": round(bid_velocity, 4),
        "avg_increment": round(avg_increment, 2),
        "urgency_multiplier": round(urgency, 2),
        "remaining_ratio": round(remaining_ratio, 3),
        "projected_final_price": round(projected_final_price, 2),
    }

    rationale = (
        f"Based on {bid_count} bid(s) so far (about {bid_velocity:.2f} bids/min) "
        f"and {remaining_minutes:.1f} minutes remaining, bidding momentum is "
        f"{'accelerating' if urgency > 1.5 else 'steady'}. "
        f"A bid of ${recommended_bid:.2f} tracks the recent increment pattern "
        f"(~${avg_increment:.2f}/bid) and has an estimated "
        f"{win_probability * 100:.0f}% chance of still being the winning bid "
        f"when the auction closes."
    )

    return {
        "recommended_bid": recommended_bid,
        "min_safe_bid": min_safe_bid,
        "win_probability": win_probability,
        "rationale": rationale,
        "features": features,
    }
