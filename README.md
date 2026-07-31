````markdown
# 🎥 YouTube AI Research Agent

An autonomous AI agent engineered to research, analyze, and summarize YouTube videos. Built with a full-stack architecture, the agent dynamically selects tools to fetch video transcripts, extract metadata, and synthesize technical summaries without hallucinating.

---

## 🚀 Features

- **Autonomous Tool Routing:** Uses LangChain to decide when to search YouTube, when to read transcripts, and when to pull thumbnails.
- **Smart Fallbacks:** If a video lacks a transcript, the agent automatically falls back to fetching metadata and chapters to generate a summary.
- **Rate-Limit Handling:** Implements exponential backoff to smoothly handle LLM API rate limits.
- **Fully Containerized:** One-click deployment using Docker and Docker Compose.

---

## 🛠️ Tech Stack

- **AI Engine:** LangChain & Groq (Llama 3 / OSS Models)
- **Backend:** FastAPI (Asynchronous API Endpoints)
- **Frontend:** Streamlit (Interactive Chat UI)
- **Data Extraction:** `yt-dlp` & `youtube-transcript-api`
- **Deployment:** Docker & Docker Compose

---

## ⚙️ How to Run Locally

### Prerequisites

Make sure you have **Docker Desktop** installed and running.

👉 https://docs.docker.com/desktop/install/windows-install/

### 1. Clone the Repository

```bash
git clone https://github.com/Muneebk06/youtube-ai-research-agent.git
cd youtube-ai-research-agent
```

### 2. Set Up Environment Variables

Create a `.env` file from the provided example:

```bash
cp backend/.env.example backend/.env
```

Open `backend/.env` and add your **Groq API Key**:

```env
GROQ_API_KEY=your_api_key_here
```

### 3. Launch with Docker

Run the following command from the project root:

```bash
docker compose up --build
```

### 4. Use the Application

Once the containers are running:

- **Frontend UI:** http://localhost:8501
- **Backend API Docs:** http://localhost:8000/docs

---

## 🧠 Agent Architecture

The agent follows a recursive reasoning loop. It accepts a user query, formulates a plan, and leverages a **ChatGroq** LLM integrated with custom Python tools to retrieve YouTube transcripts, metadata, and other relevant information. A shared in-memory cache prevents redundant API calls during a session, improving response speed while reducing token usage.

---

## 👨‍💻 Author

**Muneeb Ur Rehman**

AI Engineering Undergraduate

- GitHub: https://github.com/Muneebk06
````

x