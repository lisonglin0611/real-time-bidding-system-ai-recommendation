# AI Bid Recommendation Service

A small, independently-deployable FastAPI microservice that suggests
a competitive next bid for an auction, given its current bidding
pattern.

Kept separate from the Java backend on purpose: it can be iterated
on, scaled, or swapped out (e.g. for a trained ML model once labeled
outcome data exists) without touching the core transactional system.

## How the recommendation works

There's no historical labeled dataset ("did this bid win?") available
for a from-scratch demo project, so this uses a transparent,
feature-engineered scoring model instead of a trained one:

1. **Bid velocity** — how many bids per minute the auction has been
   getting so far.
2. **Average increment** — the typical dollar jump between consecutive
   bids in this auction's own history (falls back to 5% of the
   current highest bid if there's no history yet).
3. **Urgency multiplier** — a time-decay factor that grows from 1x to
   3x as the auction approaches its end time, modeling the common
   "sniping" pattern where bidding accelerates near close.
4. **Projected final price** — current highest bid + average
   increment × expected remaining bids (bid velocity × time
   remaining × urgency).
5. **Win probability** — a logistic function comparing the
   recommended bid to the projected final price.

All intermediate features are returned in the `features` field of the
response for transparency/debugging — and because in an interview,
"here's exactly what feeds the score, and here's how I'd replace this
with a trained regression model given real outcome data" is a much
stronger answer than a black box.

### Optional: LLM-generated rationale

If `ANTHROPIC_API_KEY` is set, the deterministic rationale template is
rewritten into a more natural sentence by Claude. Without a key, the
service falls back to the template automatically — the LLM is a
genuine enhancement, not a hard dependency, so the project runs fully
offline out of the box.

## Running locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Optional (enables LLM rationale):

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

## Running via Docker

This service is included in the root `docker-compose.yml` as
`ai-recommendation`, exposed on port `8000`.

```bash
docker compose up -d ai-recommendation
```

## API

### `GET /health`

```json
{ "status": "ok" }
```

### `POST /recommend`

Request:

```json
{
  "auction_id": "1",
  "starting_price": 50.0,
  "current_highest_bid": 72.0,
  "start_time": 1735689600000,
  "end_time": 1735776000000,
  "now": 1735700000000,
  "bid_history": [
    { "username": "alice", "amount": 55.0, "timestamp": 1735690000000 },
    { "username": "bob", "amount": 60.0, "timestamp": 1735692000000 }
  ]
}
```

Response:

```json
{
  "auction_id": "1",
  "recommended_bid": 81.44,
  "min_safe_bid": 74.5,
  "win_probability": 0.5,
  "rationale": "Based on 2 bids so far and 30 minutes remaining, a bid of $81.44 tracks the recent pace and has roughly a 50% chance of holding as the winning bid.",
  "features": {
    "bid_count": 2,
    "bid_velocity_per_minute": 0.033,
    "avg_increment": 5.0,
    "urgency_multiplier": 1.89,
    "remaining_ratio": 0.333,
    "projected_final_price": 81.44
  }
}
```

## Testing

```bash
pip install httpx
python -c "
from fastapi.testclient import TestClient
from app.main import app
client = TestClient(app)
print(client.get('/health').json())
"
```

## How this is called from the main backend

The Java backend's `RecommendationService` gathers auction + bid-history
context (from MySQL and DynamoDB) and forwards it to this service's
`/recommend` endpoint, then caches the result in Redis for a short TTL
(10 seconds) so the frontend can poll for an updated recommendation
without regenerating it on every request. See
`../backend/README.md` for details.
