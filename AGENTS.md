# Docu-Mentor: AI Agent Guide

## Project Overview
**Docu-Mentor** is a RAG-based Q&A system that uses an AI crew (CrewAI) to answer questions about technical documentation. It consists of three layers:
1. **Data Ingestion** (`scripts/ingest.py`) - Web scraping + vector embeddings
2. **AI Core** (`app/main.py`) - CrewAI hierarchical crew with 4 agents
3. **API Server** (FastAPI backend)

The system answers user questions by retrieving relevant documentation chunks and synthesizing them into coherent answers with proper source citations.

---

## Critical Startup Sequence

**Before running ANY code, this sequence must be executed:**

1. **Start ChromaDB container:**
   ```bash
   docker-compose up -d chromadb
   # Verify at: http://localhost:8000/docs
   ```

2. **Ingest documentation** (one-time or when updating docs):
   ```bash
   python scripts/ingest.py
   # Requires: GCP authentication (`gcloud auth application-default login`)
   # Creates `crewai_docs` collection in ChromaDB
   ```

3. **Start FastAPI server:**
   ```bash
   python -m uvicorn app.main:app --reload
   # Available at: http://127.0.0.1:8000/docs
   ```

**Why this order matters:** The ingestion step creates the vector database collection that the API depends on. Skipping it will cause the API to fail at `/ask` endpoint.

---

## Architecture & Data Flow

### Three-Tier Initialization Pattern
All initialization happens at **app startup**, not per-request, for performance:
- **Line 35-54 (main.py):** Global components (LLM, embeddings, ChromaDB connection, VectorStoreIndex) are initialized once
- **Graceful degradation:** If initialization fails, services set to `None` and requests return 503 errors
- **Per-request tasks:** Only Task and Crew objects are created for each user query (lines 143-186)

### Agent Hierarchy (Hierarchical Process)
```
Editor-in-Chief (manager_agent)
├─ Query Router → optimizes search query
├─ Documentation Retrieval Specialist → uses DocumentSearchTool
└─ Technical Answer Generator → synthesizes final answer
```
- Process type: `Process.hierarchical` (manager explicitly delegates)
- Manager LLM: Same Vertex AI LLM, not a separate model
- **Key pattern:** Tasks pass context via `context=[router_task]` for dependency ordering

### Document Retrieval Pipeline
1. **Scraping** (`scripts/ingest.py:28-77`): BeautifulSoup extracts text from `<article>` or `<main>` tags
2. **Chunking** (line 113): SentenceSplitter with 1024 tokens, 100-token overlap
3. **Embedding** (lines 86-90, 40): Vertex Text Embedding (`text-embedding-005`)
4. **Storage** (line 109-110): ChromaVectorStore + ChromaDB HTTP client
5. **Retrieval** (DocumentSearchTool, line 67): VectorIndexRetriever with `similarity_top_k=5`

---

## Project-Specific Conventions

### GCP Authentication Required
- **Environment variable:** `GOOGLE_CLOUD_PROJECT` must be set before running
- **Setup:** `export GOOGLE_CLOUD_PROJECT=your-actual-gcp-project-id`
- **Authentication method:** `gcloud auth application-default login` (automatic credential discovery)
- **Both files read from environment:** Lines 32 (main.py), 18 (ingest.py) read the same env var
- **Vector DB is NOT GCP:** ChromaDB is local Docker container (different from embedding/LLM services)

### Collection & Model Names (Static Configuration)
- **Line 31 (main.py):** `COLLECTION_NAME = "crewai_docs"` must match ingest.py:16
- **Line 29 (main.py):** `LLM_MODEL_NAME = "gemini-2.5-pro"` - update for newer Vertex AI models
- **Line 30 (main.py):** `EMBEDDING_MODEL_NAME = "text-embedding-005"` - critical for consistency during retrieval

**Pattern:** All configuration is at top of file, not scattered. Single source of truth per component.

### BaseTool Custom Implementation
- `DocumentSearchTool` (lines 57-76) extends `crewai_tools.BaseTool`
- Only implements `_run(self, query: str)` method, not `async_run()`
- Returns `List[str]` (raw text chunks) for agent consumption
- Tool is instantiated once (line 76) and reused across all requests

### Error Handling: "Fail Gracefully, Report Clearly"
- Missing dependencies don't crash the app; they return 503 with detail
- ChromaDB connection errors are caught and reported (line 50-52)
- All initialization wrapped in try-except (not per-request queries)

---

## Common Development Workflows

### Testing Agent Outputs
- Use `/docs` endpoint (Swagger UI) to manually test `/ask` with different questions
- Check `verbose=True` logs in terminal to see agent reasoning and tool calls
- **Tip:** Ctrl+F in logs for "Task" to track which agent is executing

### Debugging Vector Retrieval
1. Check ChromaDB is running: `curl http://localhost:8000/docs`
2. Verify collection exists: `db.list_collections()` in Python REPL
3. Inspect retrieved nodes: Add print statements in DocumentSearchTool._run() (line 73)

### Updating Documentation Source
1. Change `DOCS_URL` in ingest.py:15
2. Delete old collection: `db.delete_collection("crewai_docs")`
3. Re-run ingestion with new URL
4. **Pattern:** Web scraper handles same-domain crawling automatically (prevents external links)

### Adding New Agents
- Create new `Agent()` with unique role/goal
- Add `tools=[...]` if the agent needs document access
- Create corresponding `Task()` and add to crew's agents/tasks lists
- Update hierarchical delegation by modifying manager_agent's context

---

## Integration Points & Dependencies

| Component | Technology | Critical Config | Failure Mode |
|-----------|-----------|-----------------|--------------|
| Document Store | ChromaDB 0.4.24 | Docker on localhost:8000 | 503 "Service not ready" |
| LLM | Vertex AI Gemini 2.5 Pro | GCP project ID + auth | 503 initialization error |
| Embeddings | Vertex Text Embedding 005 | Same GCP project | Mismatched embeddings during retrieval |
| RAG Library | LlamaIndex 0.10.34 | Chroma vector store plugin | Missing dependencies during ingest |
| Crew Orchestration | CrewAI 0.30.11 | Agent/Task/Crew object hierarchy | Task context ordering (dependencies) |
| Web Framework | FastAPI 0.110.0 | `/ask` POST endpoint only | No web UI; use `/docs` for testing |
| Web Scraping | BeautifulSoup 4.12.3 | HTML selector strategy | Needs adjustment for non-standard doc sites |

---

## Key Files & Their Responsibilities

- **app/main.py (200 lines):** Complete app - initialization, agents, crew, API endpoint
- **scripts/ingest.py (137 lines):** One-shot ingestion - web scraper + embedding pipeline
- **docker-compose.yml:** Just ChromaDB; other services are managed services (Vertex AI)
- **requirements.txt:** Pinned versions (0.30.11 CrewAI is specific; don't auto-upgrade)
- **docu-mentor.md:** Architecture rationale (read for "why" decisions, not implementation details)

---

## Special Notes for AI Agents

- **Version Pinning:** CrewAI 0.30.11 is NOT the latest but is tested. Upgrades may break `Process.hierarchical` behavior.
- **No Streaming Yet:** The `/ask` endpoint returns full result, not streamed chunks (FastAPI comment on line 195 suggests streaming is a future feature).
- **Single Query per Request:** Each POST to `/ask` creates a new Crew instance. This is intentional (stateless design).
- **Source Metadata:** Retrieved documents include `metadata={'source': url}` but aren't explicitly returned to user (agents could cite these).


