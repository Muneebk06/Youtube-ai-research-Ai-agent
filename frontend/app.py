import time
import os
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="YouTube AI Agent",
    page_icon="🎬",
    layout="wide",
)

# A light touch of custom styling — kept minimal so it still looks like
# Streamlit and doesn't fight the framework's own theming.
st.markdown(
    """
    <style>
        .result-card {
            padding: 1.25rem 1.5rem;
            border-radius: 0.75rem;
            border: 1px solid rgba(128, 128, 128, 0.25);
        }
        .stButton > button {
            border-radius: 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


FASTAPI_URL = os.environ.get("FASTAPI_URL", "http://127.0.0.1:8000/api/summarize")
EXAMPLE_QUERIES = [
    "Show top 2 videos about Generative AI, get thumbnails, and summarize each.",
    "Find the most popular Git and GitHub tutorial and list the top 3 commands beginners must know.",
    "Find a top video about deploying TensorFlow computer vision models and give a step-by-step summary of the architecture.",
]

if "query_input" not in st.session_state:
    st.session_state.query_input = ""
if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts: query, response, elapsed

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("💡 Try an example")
    for example in EXAMPLE_QUERIES:
        if st.button(example, use_container_width=True):
            st.session_state.query_input = example

    st.divider()
    st.header("ℹ️ About this agent")
    st.markdown(
        "This agent runs on Groq's **free tier**, which has a small "
        "shared token budget. If a query touches multiple videos or "
        "retries a failed step, you may occasionally see it pause and "
        "wait a few seconds — that's expected, not a bug."
    )

    if st.session_state.history:
        st.divider()
        st.header("🕘 This session")
        for i, item in enumerate(reversed(st.session_state.history), start=1):
            with st.expander(f"{item['query'][:60]}{'…' if len(item['query']) > 60 else ''}"):
                st.caption(f"{item['elapsed']:.1f}s")
                st.markdown(item["response"])

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🎬 YouTube AI Research Assistant")
st.markdown(
    "Powered by **LangChain**, **Groq**, and **FastAPI**. "
    "Enter a topic or query, and the autonomous agent will search YouTube, "
    "extract transcripts, and summarize the content for you."
)
st.divider()

# ---------------------------------------------------------------------------
# User input form
# ---------------------------------------------------------------------------
with st.form("agent_form"):
    user_query = st.text_input(
        "What videos should the agent research for you?",
        key="query_input",
        placeholder="e.g., Show top 2 videos about Generative AI, get thumbnails, and summarize each.",
    )
    submit_button = st.form_submit_button("🚀 Run Agent", type="primary")

# ---------------------------------------------------------------------------
# Execution & display
# ---------------------------------------------------------------------------
if submit_button:
    if not user_query.strip():
        st.warning("Please enter a valid query before running the agent.")
    else:
        spinner_msg = (
            "🤖 Agent is analyzing YouTube... this can take a minute or two, "
            "especially if the free-tier rate limit kicks in and the agent "
            "has to pause and retry."
        )
        with st.spinner(spinner_msg):
            client_start = time.time()
            try:
                # Long timeout on purpose: worst-case, the agent can hit
                # several rate-limit backoffs in a row before it recovers,
                # and we'd rather wait than show a false failure.
                response = requests.post(
                    FASTAPI_URL, json={"query": user_query}, timeout=300
                )

                if response.status_code == 200:
                    data = response.json()
                    result_text = data.get("response", "No output returned.")
                    elapsed = data.get("elapsed_seconds", time.time() - client_start)

                    st.success("Agent finished the research task!")
                    col1, col2 = st.columns([1, 5])
                    with col1:
                        st.metric("Time taken", f"{elapsed:.1f}s")

                    st.subheader("Research Summary")
                    with st.container(border=True):
                        st.markdown(result_text)

                    st.session_state.history.append(
                        {"query": user_query, "response": result_text, "elapsed": elapsed}
                    )
                elif response.status_code == 429:
                    detail = response.json().get("detail", response.text)
                    st.warning(
                        f"⏳ Rate limited by Groq for longer than this app will wait: {detail}"
                    )
                else:
                    st.error(f"Backend Error ({response.status_code}): {response.text}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "Could not connect to the FastAPI backend! Make sure "
                    "`uvicorn main:app --reload` is running on "
                    "http://127.0.0.1:8000."
                )
            except requests.exceptions.Timeout:
                st.error(
                    "The agent took longer than 5 minutes — it may be stuck "
                    "on repeated rate limiting. Try a simpler query (fewer "
                    "videos, or drop thumbnails/metadata from the ask)."
                )
            except Exception as e:
                st.error(f"An unexpected error occurred: {str(e)}")

st.divider()
st.caption("Built with LangChain + Groq + FastAPI + Streamlit.")