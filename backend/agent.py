# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
import warnings
warnings.filterwarnings("ignore")

import os
from dotenv import load_dotenv

# Load environment variables from .env file automatically
load_dotenv()
import re
import json
import logging
import time
from typing import List, Dict

# yt-dlp fights an ongoing cat-and-mouse battle with YouTube's anti-bot /
# player changes. If you start seeing errors like "The page needs to be
# reloaded" or "Requested format is not available", it's almost never your
# code — it means yt-dlp is temporarily behind YouTube's latest change.
# Fix: pip install -U yt-dlp (maintainers usually patch within a day or two).
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

logging.getLogger('yt_dlp').setLevel(logging.ERROR)

# --- API KEY -------------------------------------------------------------
# NEVER hardcode a real key, even as a "fallback" default — that IS
# hardcoding it. Put it in backend/.env (gitignored) as:
#   GROQ_API_KEY=gsk_...your real key...
# Get a key at: https://console.groq.com/keys
groq_key = os.environ.get("GROQ_API_KEY")
if not groq_key:
    raise ValueError(
        "GROQ_API_KEY is not set. Get one at https://console.groq.com/keys "
        "and set it in backend/.env before running this script."
    )

# NOTE: llama-3.3-70b-versatile was deprecated by Groq on 2026-06-17 and is
# being decommissioned by August 2026 — if a previously-working version of
# this script stops working with a "model not found"-type error, this is
# almost certainly why, independent of anything else in this file.
# Model lineups change often — check the live list before you run this:
# https://console.groq.com/docs/models
#
# IMPORTANT — shared free-tier budget: this model supports a 131K token
# context window, but Groq's FREE TIER enforces a much smaller tokens-per-
# minute AND tokens-per-day budget on top of that (check your real numbers
# at https://console.groq.com/settings/limits). That budget is shared
# across EVERY request your API key makes for THIS MODEL — including
# concurrent requests from the FastAPI server (see the Lock in main.py,
# which exists because of this). Every call in this agent resends the full
# growing message history, so the budget gets consumed fast. max_tokens
# below caps the completion size; MAX_TEXT_CHARS below (in the tools
# section) caps the input size.
#
# Groq's rate limits are PER MODEL, not per account — switching models
# gets you a completely separate daily budget. openai/gpt-oss-20b is also
# currently the fastest model Groq hosts (much higher output tokens/sec
# than 120b), at some cost to reasoning quality — plenty for a tool-calling
# summarization task like this one. Override without touching code by
# setting GROQ_MODEL in backend/.env, e.g.:
#   GROQ_MODEL=openai/gpt-oss-20b
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
llm = ChatGroq(
    model=GROQ_MODEL,
    api_key=groq_key,
    max_tokens=1024,
)

print(f"LLM Initialized ({GROQ_MODEL}) and Connected Successfully with Groq!\n")

# --- AGENT BEHAVIOR RULES -------------------------------------------------
# Forces the model to look at real video content before "summarizing" it,
# instead of just paraphrasing the title, and keeps it from burning through
# the shared token budget on redundant work.
SYSTEM_PROMPT = SystemMessage(content=(
    "You are a YouTube research assistant with tools to search videos, "
    "fetch transcripts, get metadata, and get thumbnails.\n\n"
    "TOOL CONVENTIONS:\n"
    "- Every tool except extract_video_id takes a `video_id` "
    "(the 11-character YouTube ID), not a full URL.\n"
    "- If you only have a URL, call extract_video_id first to get the ID.\n"
    "- search_youtube results already include a `video_id` field — reuse "
    "that value directly, do not invent or guess IDs.\n\n"
    "RULES:\n"
    "1. Before writing any summary of a video's content, you MUST call "
    "fetch_transcript for that video. If fetch_transcript fails or returns "
    "no transcript, fall back to get_full_metadata and summarize based on "
    "its description/chapters instead.\n"
    "2. NEVER write a summary based only on a video's title. A title is not "
    "a substitute for content.\n"
    "3. If both the transcript and metadata are unavailable for a video, "
    "say so explicitly instead of guessing.\n"
    "4. If a tool call fails for a given video, you may retry it ONCE. If "
    "it fails a second time for that same video, stop calling that tool "
    "for that video, note in your final answer that it was unavailable, "
    "and move on. Do not repeat the same failing call more than twice.\n"
    "5. PRIORITY ORDER: first get transcripts and write the requested "
    "summaries for every video asked about — that is the main task. "
    "Thumbnails and extended metadata are secondary extras: attempt them "
    "after the summaries are covered, and if you're running low on tool "
    "calls, skip remaining extras rather than leave a summary unwritten.\n"
    "6. BE EFFICIENT — the token budget for this whole run is small and "
    "shared: never call the same tool with the exact same arguments more "
    "than once, you already have that result if you've called it before "
    "in this conversation. When the user asks about a SINGLE video (e.g. "
    "'the most popular', 'the top video', 'a video about X'), pick ONE "
    "candidate from your search results and commit to it. The ONE exception: "
    "if your chosen candidate has no usable transcript, you may try the "
    "transcript of ONE alternate candidate as a fallback — but stop there; "
    "do not fetch metadata or transcripts for a third candidate 'just in "
    "case'.\n"
    "7. NEVER substitute your own general knowledge for content you were "
    "supposed to retrieve, without saying so. If you end up unable to get a "
    "usable transcript for any candidate and answer from general knowledge "
    "instead of the video's actual content, you MUST say this explicitly "
    "and clearly in your final answer (e.g. 'Note: no transcript was "
    "available for this video, so the following is general knowledge on "
    "the topic, not confirmed content from the video itself') — never "
    "present general knowledge as if it were the video's content.\n"
    "8. MINIMIZE ROUND TRIPS — each back-and-forth with you costs real time "
    "and a real chunk of a small daily budget. When you need several "
    "independent pieces of information (e.g. transcripts for multiple "
    "candidate videos, or metadata AND thumbnails for the same video), "
    "request all of those tool calls together in the SAME turn instead of "
    "one at a time across several turns. Call search_youtube at most TWICE "
    "in a single run — work with what you get rather than repeatedly "
    "reformulating the query hoping for a better match."
))

# ==========================================
# 2. DEFINING THE TOOLS
# ==========================================

# Raw transcripts/descriptions can run to thousands of tokens for longer
# videos. Left uncapped, two or three of these stacked in the same message
# history is enough to blow past Groq's free-tier tokens-per-minute budget
# in a single agent run (see the note above the ChatGroq() call). ~4000
# characters is roughly 1000 tokens for English text (~4 chars/token) —
# tune this down further if you're still hitting length errors, or up if
# you're on a paid tier with more headroom.
MAX_TEXT_CHARS = 4000


def _truncate(text: str, limit: int = MAX_TEXT_CHARS) -> str:
    if text and len(text) > limit:
        return text[:limit] + f"... [truncated, {len(text)} chars total]"
    return text


@tool
def extract_video_id(url: str) -> str:
    """Extracts the 11-character YouTube video ID from a URL."""
    pattern = r'(?:v=|be/|embed/)([a-zA-Z0-9_-]{11})'
    match = re.search(pattern, url)
    return match.group(1) if match else "Error: Invalid YouTube URL"


@tool
def fetch_transcript(video_id: str, language: str = "en") -> str:
    """Fetches the transcript of a YouTube video given its video_id. Call this before summarizing any video's content."""
    try:
        # Instance-based API (the old static get_transcript() was removed
        # in current versions of youtube-transcript-api).
        ytt_api = YouTubeTranscriptApi()
        fetched = ytt_api.fetch(video_id, languages=[language])
        full_text = " ".join(snippet.text for snippet in fetched)
        return _truncate(full_text)
    except Exception as e:
        # Common causes: captions disabled for this video, or (if you're
        # running this on a cloud/server IP) YouTube rate-limiting/blocking
        # requests from datacenter IPs.
        return f"Error: {str(e)}"


@tool
def search_youtube(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Search YouTube for videos matching the query. Returns each result's title, video_id, and url."""
    # Hard cap regardless of what's requested — more than 5 candidates
    # rarely changes the outcome and just bloats every subsequent message
    # in this conversation with extra rows the model has to re-read.
    max_results = min(max_results, 5)
    try:
        opts = {'quiet': True, 'extract_flat': True, 'logger': logging.getLogger('yt_dlp')}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(f"ytsearch{max_results}:{query}", download=False)
            return [
                {
                    "title": entry.get("title"),
                    "video_id": entry.get("id"),
                    "url": f"https://youtu.be/{entry.get('id')}",
                }
                for entry in info.get("entries", [])
            ]
    except Exception as e:
        return [{"error": str(e)}]


@tool
def get_full_metadata(video_id: str) -> dict:
    """Extract metadata for a YouTube video given its video_id, including title, views, duration, channel, likes, comments, description, and chapters."""
    try:
        url = f"https://youtu.be/{video_id}"
        with yt_dlp.YoutubeDL({'quiet': True, 'logger': logging.getLogger('yt_dlp')}) as ydl:
            info = ydl.extract_info(url, download=False)
            return {
                'title': info.get('title'),
                'description': _truncate(info.get('description')),
                'views': info.get('view_count'),
                'duration': info.get('duration'),
                'channel': info.get('uploader'),
                'likes': info.get('like_count'),
                'comments': info.get('comment_count'),
                'chapters': info.get('chapters', [])
            }
    except Exception as e:
        return {"error": str(e)}


@tool
def get_thumbnails(video_id: str) -> List[Dict]:
    """Get available thumbnails for a YouTube video given its video_id."""
    try:
        url = f"https://youtu.be/{video_id}"
        with yt_dlp.YoutubeDL({'quiet': True, 'logger': logging.getLogger('yt_dlp')}) as ydl:
            info = ydl.extract_info(url, download=False)
            thumbnails = []
            for t in info.get('thumbnails', []):
                if 'url' in t:
                    thumbnails.append({
                        "url": t['url'],
                        "width": t.get('width'),
                        "height": t.get('height'),
                        "resolution": f"{t.get('width', '')}x{t.get('height', '')}".strip('x')
                    })
            return thumbnails
    except Exception as e:
        return [{"error": f"Failed to get thumbnails: {str(e)}"}]


# ==========================================
# 3. BINDING TOOLS TO AI
# ==========================================
tools = [extract_video_id, fetch_transcript, search_youtube, get_full_metadata, get_thumbnails]
tool_mapping = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)


# ==========================================
# 4. BUILDING THE RECURSIVE AGENT (THE BRAIN)
# ==========================================
MAX_ITERATIONS = 12  # safety cap so a stuck loop can't run forever


class RateLimitTooLong(Exception):
    """Raised when Groq reports a suggested wait long enough that we should
    fail fast and tell the caller, rather than block the whole server."""
    pass


# If Groq asks us to wait longer than this for a single retry, don't sleep
# through it — a request handler blocking for minutes (while holding
# main.py's concurrency lock, freezing every other request too) is worse
# than just failing fast with a clear "try again later" message. A wait
# measured in minutes rather than seconds usually means you've hit a
# longer-window quota (daily tokens/requests), not the per-minute limit —
# check https://console.groq.com/settings/limits to confirm.
MAX_SINGLE_WAIT_SECONDS = 30.0


def invoke_with_retry(messages, runnable=None, max_retries: int = 5, base_wait: float = 5.0):
    """Call the LLM, automatically waiting out Groq's free-tier rate limits.

    Groq's 429 response tells you exactly how long to wait, but the exact
    phrasing varies ("try again in 3.71s" vs "try again in 1m2.5s" for
    longer waits) — we match both rather than assuming one fixed shape, and
    only fall back to blind exponential backoff (capped at 60s/attempt) if
    we truly can't parse a suggested wait from the error at all. Waits
    longer than MAX_SINGLE_WAIT_SECONDS fail fast instead of sleeping.
    """
    runnable = runnable or llm_with_tools
    for attempt in range(max_retries):
        try:
            return runnable.invoke(messages)
        except Exception as e:
            msg = str(e)
            if "rate_limit" in msg.lower() or "429" in msg:
                wait_s = None
                m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", msg, re.IGNORECASE)
                if m:
                    minutes = float(m.group(1)) if m.group(1) else 0.0
                    seconds = float(m.group(2))
                    wait_s = minutes * 60 + seconds
                if wait_s is None:
                    wait_s = min(base_wait * (2 ** attempt), 60.0)
                if wait_s > MAX_SINGLE_WAIT_SECONDS:
                    raise RateLimitTooLong(
                        f"Groq is asking for a {wait_s:.0f}s wait (~{wait_s / 60:.1f} min) "
                        f"before the next request. That's long enough it's likely a daily "
                        f"quota, not the per-minute limit — check your usage at "
                        f"https://console.groq.com/settings/limits. Not waiting it out "
                        f"here since that would block every other request to this server. "
                        f"Groq's raw message: {msg}"
                    )
                print(f"[!] Rate limited — waiting {wait_s:.1f}s (retry {attempt + 1}/{max_retries})...")
                time.sleep(wait_s + 0.5)  # small buffer past what Groq asked for
                continue
            raise
    raise RuntimeError(f"Still rate-limited after {max_retries} retries — try again in a minute.")


def _cache_key(tool_call):
    return (tool_call["name"], tuple(sorted(tool_call["args"].items())))


# --- Cross-request cache ----------------------------------------------------
# The per-run `cache` dict below (fresh per agent invocation) stops a single
# run from re-fetching the same thing twice. This second cache is different:
# it lives for the life of the server process and is shared ACROSS requests.
# During dev, the same query (or the same underlying video) gets tested
# repeatedly — every repeat currently re-pays the full yt-dlp network cost
# AND the full re-transcription-into-context cost. A short TTL (video
# metadata/transcripts don't meaningfully change minute to minute) turns
# a repeated test into an instant cache hit instead. Tune the TTL down if
# you need fresher data, or up if you're mostly iterating on prompt/agent
# logic rather than on the underlying video data.
_GLOBAL_TOOL_CACHE: dict = {}
GLOBAL_CACHE_TTL_SECONDS = 3600  # 1 hour


def _global_cache_get(key):
    entry = _GLOBAL_TOOL_CACHE.get(key)
    if entry is None:
        return None
    value, cached_at = entry
    if time.time() - cached_at > GLOBAL_CACHE_TTL_SECONDS:
        del _GLOBAL_TOOL_CACHE[key]
        return None
    return value


def _global_cache_set(key, value):
    _GLOBAL_TOOL_CACHE[key] = (value, time.time())


def execute_tool(tool_call, cache: dict):
    """Execute a single tool call and return a ToolMessage.

    `cache` is per-run (fresh dict per top-level agent invocation, see
    recursive_chain below) — it stops the model from paying the network +
    token cost twice when it asks for the exact same tool+args again within
    ONE run. `_GLOBAL_TOOL_CACHE` goes further and persists across separate
    requests to this server for GLOBAL_CACHE_TTL_SECONDS.
    """
    key = _cache_key(tool_call)
    if key in cache:
        print(f"[*] Reusing cached result (this run) for {tool_call['name']} | Args: {tool_call['args']}")
        return ToolMessage(content=cache[key], tool_call_id=tool_call["id"])

    global_hit = _global_cache_get(key)
    if global_hit is not None:
        print(f"[*] Reusing cached result (cross-request) for {tool_call['name']} | Args: {tool_call['args']}")
        cache[key] = global_hit
        return ToolMessage(content=global_hit, tool_call_id=tool_call["id"])

    print(f"[*] AI is using tool: {tool_call['name']} | Args: {tool_call['args']}")
    start = time.time()
    try:
        result = tool_mapping[tool_call["name"]].invoke(tool_call["args"])
        content = json.dumps(result) if isinstance(result, (dict, list)) else str(result)
    except Exception as e:
        content = f"Error: {str(e)}"
    finally:
        print(f"    ...took {time.time() - start:.2f}s")

    cache[key] = content
    _global_cache_set(key, content)
    return ToolMessage(content=content, tool_call_id=tool_call["id"])


def process_tool_calls(messages, cache: dict):
    """Process every tool call requested in the last AI message."""
    last_message = messages[-1]
    tool_messages = [execute_tool(tc, cache) for tc in getattr(last_message, 'tool_calls', [])]
    updated_messages = messages + tool_messages
    next_ai_response = invoke_with_retry(updated_messages)
    return updated_messages + [next_ai_response]


def should_continue(messages):
    """Check if you need another iteration"""
    last_message = messages[-1]
    return bool(getattr(last_message, 'tool_calls', None))


def _recursive_chain(messages, cache: dict, iteration=0):
    """Recursively process tool calls until completion or the iteration cap is hit"""
    if iteration >= MAX_ITERATIONS:
        print(f"[!] Hit max iterations ({MAX_ITERATIONS}) — asking the model to wrap up with what it has.")
        # Without this, the loop would return mid-tool-call: the last message
        # would be an unfinished AIMessage with empty .content. Using plain
        # `llm` (no tools bound) makes it structurally impossible for the
        # model to request yet another tool call here.
        wrap_up = HumanMessage(content=(
            "You've reached the tool-call limit for this run. Do not call "
            "any more tools. Using only the information already gathered "
            "above, give your best answer now, and explicitly note anything "
            "you couldn't retrieve."
        ))
        final = invoke_with_retry(messages + [wrap_up], runnable=llm)
        return messages + [wrap_up, final]
    if should_continue(messages):
        new_messages = process_tool_calls(messages, cache)
        return _recursive_chain(new_messages, cache, iteration + 1)
    return messages


def _run_recursive_chain(messages):
    # A fresh cache per top-level call — safe under concurrent FastAPI
    # requests, since each call gets its own dict, not a shared global.
    return _recursive_chain(messages, cache={})


recursive_chain = RunnableLambda(_run_recursive_chain)

# This is the final pipeline
universal_chain = (
        RunnableLambda(lambda x: [SYSTEM_PROMPT, HumanMessage(content=x["query"])])
        | RunnableLambda(lambda messages: messages + [invoke_with_retry(messages)])
        | recursive_chain
)


## FAST API

def run_agent_query(query: str) -> str:
    """Entry point called by the FastAPI server."""
    start = time.time()
    try:
        response = universal_chain.invoke({"query": query})
        print(f"[agent] done in {time.time() - start:.2f}s")
        return response[-1].content
    except RateLimitTooLong as e:
        print(f"[agent] rate limited too long after {time.time() - start:.2f}s: {e}")
        raise  # let main.py turn this into a proper 429 instead of a 200
    except Exception as e:
        print(f"[agent] failed after {time.time() - start:.2f}s: {e}")
        return f"An error occurred in the agent loop: {str(e)}"


# ==========================================
# 5. TEST THE AGENT
# ==========================================
if __name__ == "__main__":
    print("===== RUNNING UNIVERSAL AGENT =====")

    query_text = "Show top 2 YouTube videos about Generative AI, get their thumbnails, and give me a 3 sentence summary of each."

    print(f"\nUser Query: {query_text}\n")

    run_start = time.time()
    try:
        response = universal_chain.invoke({"query": query_text})
        print("\n===== FINAL AI RESPONSE =====")
        print(response[-1].content)
    except Exception as e:
        print(f"Error occurred: {e}")
    finally:
        print(f"\n[total run time: {time.time() - run_start:.2f}s]")