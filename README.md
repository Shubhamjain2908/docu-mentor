# Docu-Mentor: AI-Powered Documentation Q&A System

A production-ready RAG (Retrieval-Augmented Generation) system powered by CrewAI that transforms technical documentation into an intelligent Q&A assistant. Ask natural language questions and get synthesized, source-cited answers from any documentation site.

## 🎯 What This Project Does

**Problem:** Searching through dense technical documentation is tedious. Finding a specific answer requires `Ctrl+F` hunting and reading irrelevant sections.

**Solution:** Docu-Mentor creates a specialized AI crew that:
1. **Analyzes** your question and reformulates it for optimal search
2. **Retrieves** relevant documentation chunks from a vector database
3. **Synthesizes** a coherent, source-cited answer
4. **Edits** the final response for quality and accuracy

Instead of links, users get direct answers backed by the actual documentation.

## 🏗️ Architecture

### Three Layers

```
┌─────────────────────────────────────────────────┐
│ API Layer (FastAPI)                             │
│ └─ /ask endpoint for Q&A requests               │
└─────────────────────────────────────────────────┘
               ⬇
┌─────────────────────────────────────────────────┐
│ AI Core (CrewAI - Hierarchical Crew)            │
│ ├─ Query Router (optimizes search terms)        │
│ ├─ Retrieval Specialist (searches documents)    │
│ ├─ Answer Generator (synthesizes response)      │
│ └─ Editor-in-Chief (manager/quality control)    │
└─────────────────────────────────────────────────┘
               ⬇
┌─────────────────────────────────────────────────┐
│ Data Layer                                      │
│ ├─ ChromaDB (vector database)                   │
│ ├─ LlamaIndex (RAG pipeline)                    │
│ └─ Vertex AI Embeddings (text-embedding-005)    │
└─────────────────────────────────────────────────┘
```

### Data Flow

```
User Question
    ⬇
Query Router → reformulates query
    ⬇
DocumentSearchTool → retrieves chunks (top-5 similar)
    ⬇
Answer Generator → synthesizes with sources
    ⬇
Editor-in-Chief → final quality check
    ⬇
JSON Response {"answer": "..."}
```

## 📋 Prerequisites

### Required Services
- **GCP Vertex AI** access (for Gemini LLM + Text Embeddings)
- **Docker** (for ChromaDB container)
- **Python 3.9+**

### Required Accounts
- Active GCP project with:
  - Vertex AI API enabled
  - `gcloud auth application-default login` configured locally

## 🚀 Quick Start

### 1. Setup Environment Variables

```bash
# Set your GCP project ID (REQUIRED)
export GOOGLE_CLOUD_PROJECT=your-actual-gcp-project-id

# Optional: Set GCP region (defaults to us-central1)
export GOOGLE_CLOUD_REGION=us-central1
```

Verify authentication:
```bash
gcloud auth application-default login
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Start ChromaDB

```bash
docker-compose up -d chromadb

# Verify it's running:
curl http://localhost:8000/docs
```

### 4. Ingest Documentation

This creates a vector database of the documentation:

```bash
python scripts/ingest.py
```

**Output:** Creates `crewai_docs` collection in ChromaDB with 1024-token chunks (100-token overlap).

⚠️ **Important:** This must complete successfully before starting the API.

### 5. Start the API Server

```bash
python -m uvicorn app.main:app --reload
```

**Available at:** http://127.0.0.1:8000

### 6. Test via Swagger UI

Open browser to: **http://127.0.0.1:8000/docs**

Try the `/ask` endpoint with a question like:
```json
{
  "question": "How do I set up a hierarchical CrewAI process with a custom manager LLM?"
}
```

## 🔧 Tech Stack

| Layer | Technology | Version | Purpose |
|-------|-----------|---------|---------|
| **LLM** | Vertex AI Gemini | 2.5-pro | Reasoning & generation |
| **Embeddings** | Vertex Text Embedding | text-embedding-005 | Document vectorization |
| **Crew Orchestration** | CrewAI | 0.30.11 | Agent hierarchy & task delegation |
| **RAG Pipeline** | LlamaIndex | 0.10.34 | Document loading & retrieval |
| **Vector Database** | ChromaDB | 0.4.24 | Persistent vector storage |
| **Web Scraping** | BeautifulSoup | 4.12.3 | Documentation extraction |
| **API Framework** | FastAPI | 0.110.0 | REST endpoint |
| **Web Server** | Uvicorn | 0.29.0 | ASGI server |

## 📁 Project Structure

```
docu-mentor/
├── app/
│   └── main.py              # FastAPI app + CrewAI crew definition
├── scripts/
│   └── ingest.py            # One-time: web scraper + vector DB setup
├── docker-compose.yml       # ChromaDB container config
├── requirements.txt         # Python dependencies (pinned versions)
├── AGENTS.md               # AI agent development guide
├── README.md               # This file
└── docu-mentor.md          # Architecture design document
```

## 🛠️ Common Workflows

### Test a Question Manually
```bash
# Terminal 1: Start API
python -m uvicorn app.main:app --reload

# Terminal 2: Send request
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?"}'
```

### Debug Vector Retrieval
```python
# Python REPL
import chromadb
db = chromadb.HttpClient(host="localhost", port=8000)
collections = db.list_collections()
print(f"Collections: {[c.name for c in collections]}")

# Check document count
collection = db.get_collection("crewai_docs")
print(f"Documents: {collection.count()}")
```

### Update Documentation Source
```bash
# 1. Update URL
# Edit scripts/ingest.py: DOCS_URL = "https://new-docs-url.com"

# 2. Delete old collection
python -c "import chromadb; db = chromadb.HttpClient(host='localhost', port=8000); db.delete_collection('crewai_docs')"

# 3. Re-ingest
python scripts/ingest.py
```

### Add a New Agent to the Crew
1. Create an `Agent()` with unique role/goal in `app/main.py`
2. Optionally add tools: `tools=[search_tool]`
3. Create a corresponding `Task()`
4. Add both to crew's `agents` and `tasks` lists
5. Update task dependencies via `context=[previous_task]`

## 🔐 Security Notes

### Authentication
- **Never hardcode GCP credentials.** Use `gcloud auth application-default login`
- Credentials are automatically discovered from:
  - GCP ADC (Application Default Credentials)
  - Service account JSON (if `GOOGLE_APPLICATION_CREDENTIALS` env var set)
  - `~/.config/gcloud/` local auth

### Environment Variables
```bash
# REQUIRED
export GOOGLE_CLOUD_PROJECT=your-project-id

# OPTIONAL
export GOOGLE_CLOUD_REGION=us-central1  # defaults to us-central1
```

### ChromaDB Access
- ChromaDB runs locally on `localhost:8000` (not exposed to internet by default)
- No credentials needed for local access

## 🚨 Troubleshooting

### "Service not ready. Core components failed to initialize" (503 Error)

**Cause:** API couldn't initialize LLM, embeddings, or ChromaDB connection.

**Debug:**
```bash
# Check ChromaDB is running
curl http://localhost:8000/docs

# Check GCP credentials
gcloud auth application-default print-access-token

# Check collection exists
python -c "import chromadb; db = chromadb.HttpClient(host='localhost', port=8000); print(db.list_collections())"

# Check API logs for detailed error
python -m uvicorn app.main:app --reload  # Look at terminal output
```

### "GOOGLE_CLOUD_PROJECT environment variable must be set"

**Fix:**
```bash
export GOOGLE_CLOUD_PROJECT=your-actual-gcp-project-id
```

### "Collection 'crewai_docs' not found"

**Cause:** Ingestion script hasn't run yet.

**Fix:**
```bash
python scripts/ingest.py
```

### "No documents retrieved" / Empty answers

**Cause:** Documentation wasn't scraped correctly or retrieval isn't finding matches.

**Debug:**
1. Check scraper found pages: `python scripts/ingest.py` (look for "Found X pages")
2. Verify embeddings are consistent (same model in both ingest.py and main.py)
3. Reduce `similarity_top_k` in `main.py` line 67 if expecting fewer but more relevant results

### Slow response times

**Causes:**
- LLM reasoning (normal for 5-agent hierarchical crew)
- Network latency to Vertex AI
- Large documentation corpus

**Optimization:**
- Reduce agent `verbose=True` logging (reduces I/O overhead)
- Decrease `similarity_top_k` from 5 to 3 in DocumentSearchTool
- Use faster model: `text-bison-32k` instead of Gemini (trades quality for speed)

## 📊 Performance Characteristics

- **Ingestion:** ~30-120 seconds per 100 pages (depends on page size and network)
- **Per-query latency:** 15-45 seconds (LLM reasoning dominates)
- **Vector DB queries:** <100ms (local ChromaDB)
- **Document retrieval:** ~5 most similar chunks

## 🔄 CrewAI Hierarchical Process

This project uses `Process.hierarchical`:
- **Manager Agent:** Editor-in-Chief (explicit delegation)
- **Worker Agents:** Query Router, Retrieval Specialist, Answer Generator
- **Task Dependencies:** Chained via `context=[previous_task]`

```python
# Example: Only runs after router_task completes
retrieval_task = Task(
    description="...",
    agent=retrieval_agent,
    context=[router_task]  # Dependency!
)
```

## 🧠 Key Design Decisions

1. **Global Initialization:** LLM, embeddings, ChromaDB connection initialized once at startup (performance)
2. **Per-Request Crew:** New Crew/Task objects created per query (stateless, scalable)
3. **Hierarchical Delegation:** Manager makes final decisions (quality control)
4. **Version Pinning:** CrewAI 0.30.11 is specific; upgrades may break hierarchical logic
5. **No Response Streaming:** Full answer returned at once (future enhancement)

## 📚 Additional Resources

- **Design Rationale:** See `docu-mentor.md` for "why" architecture decisions
- **AI Agent Development:** See `AGENTS.md` for coding patterns and conventions
- **CrewAI Docs:** https://docs.crewai.com/
- **LlamaIndex Docs:** https://docs.llamaindex.ai/

## 📝 License

[Add your license here]

## 🤝 Contributing

[Add contribution guidelines here]

