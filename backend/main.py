import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agent import run_agent_query, RateLimitTooLong

# Initialize the API
app = FastAPI(
    title="YouTube AI Agent API",
    description="REST API to trigger the LangChain YouTube summarization agent.",
)

# Enable CORS so our Streamlit frontend can talk to this backend.
# allow_origins=["*"] is fine for local development; if you ever deploy this
# publicly, replace it with your actual frontend origin(s).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Why this lock exists --------------------------------------------------
# Groq's free-tier tokens-per-minute budget is tied to your API key, not to
# any single request. FastAPI runs sync `def` routes in a thread pool, so
# two people (or two Streamlit tabs) hitting /api/summarize at the same
# moment would run two agent loops concurrently against the SAME shared
# budget — each would look correct in isolation, but they'd throttle each
# other far faster than either would alone. Serializing runs with a lock
# trades a bit of latency under concurrent load for actually finishing
# requests instead of both failing. If you upgrade off the free tier and
# have real budget for concurrency, this is the line to remove.
_agent_lock = threading.Lock()


# Define the structure of incoming requests and outgoing responses
class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    response: str
    elapsed_seconds: float


# Health check route (just to make sure the server is awake)
@app.get("/")
def read_root():
    return {"status": "online", "message": "Backend is running!"}


# The main AI generation route
@app.post("/api/summarize", response_model=QueryResponse)
def summarize_endpoint(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    print(f"\n[API] Received new request: {request.query}")
    start = time.time()

    with _agent_lock:
        try:
            result = run_agent_query(request.query)
        except RateLimitTooLong as e:
            # Fails fast rather than sleeping through a long wait while
            # holding the lock — see the comment on MAX_SINGLE_WAIT_SECONDS
            # in agent.py for why.
            raise HTTPException(status_code=429, detail=str(e))
        except Exception as e:
            # run_agent_query already catches its own errors and returns
            # them as text, so landing here means something truly
            # unexpected happened (e.g. a config/import problem) — that's
            # a genuine 500, not a "the agent tried and struck out" case.
            raise HTTPException(status_code=500, detail=f"Agent crashed: {e}")

    elapsed = time.time() - start
    print(f"[API] Request finished in {elapsed:.2f}s")

    return QueryResponse(response=result, elapsed_seconds=round(elapsed, 2))