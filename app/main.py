import os
import chromadb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

# CrewAI Imports
from crewai import Agent, Task, Crew, Process
from crewai_tools import BaseTool

# Set environment variables FIRST, before importing Google Cloud libraries
# GCP_PROJECT_ID should be set in environment variables (e.g., export GOOGLE_CLOUD_PROJECT=your-project-id)
if "GOOGLE_CLOUD_PROJECT" not in os.environ:
    raise ValueError("GOOGLE_CLOUD_PROJECT environment variable must be set. Run: export GOOGLE_CLOUD_PROJECT=your-gcp-project-id")

if "GOOGLE_CLOUD_REGION" not in os.environ:
    os.environ["GOOGLE_CLOUD_REGION"] = "us-central1"

# LLM and Embedding Model Imports
from langchain_google_vertexai import ChatVertexAI
from llama_index.core import VectorStoreIndex, QueryBundle
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.vertex import VertexTextEmbedding
from llama_index.core.retrievers import VectorIndexRetriever
from google.auth import default

# Get default credentials (after setting environment variables)
credentials, project = default()

# --- Configuration ---
# This should match the GCP project you have configured with `gcloud auth application-default login`
GCP_PROJECT_ID = os.environ["GOOGLE_CLOUD_PROJECT"]
LLM_MODEL_NAME = "gemini-2.5-pro"
EMBEDDING_MODEL_NAME = "text-embedding-005"
COLLECTION_NAME = "crewai_docs"

# --- Initialize Global Components ---
# This is done once when the app starts to avoid reloading models on every request
try:
    # LLM for the agents
    llm = ChatVertexAI(model=LLM_MODEL_NAME, project=GCP_PROJECT_ID, credentials=credentials)

    # Embedding model for the retriever
    embed_model = VertexTextEmbedding(model_name=EMBEDDING_MODEL_NAME, project=GCP_PROJECT_ID, credentials=credentials)

    # ChromaDB client
    db = chromadb.HttpClient(host="localhost", port=8000)
    chroma_collection = db.get_collection(COLLECTION_NAME)

    # LlamaIndex components
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model)

except Exception as e:
    print(f"Error initializing global components: {e}")
    # Handle initialization failure, maybe exit or log a critical error
    llm = None
    index = None

# --- Custom Tool for Document Retrieval ---
class DocumentSearchTool(BaseTool):
    name: str = "Documentation Search"
    description: str = "Searches the CrewAI documentation to find relevant information for a given query."

    def _run(self, query: str) -> List[str]:
        """Use the tool."""
        if not index:
            return ["Error: Vector index is not initialized."]
        
        # Create a retriever
        retriever = VectorIndexRetriever(index=index, similarity_top_k=5)
        
        # Retrieve nodes
        nodes = retriever.retrieve(QueryBundle(query_str=query))
        
        # Extract text from nodes
        return [node.get_content() for node in nodes]

# Instantiate the tool
search_tool = DocumentSearchTool()

# --- Agent Definitions ---
# The Router Agent
query_router = Agent(
    role="Query Router",
    goal="Analyze the user's query and reformulate it to be highly effective for a vector database search. "
         "Identify key terms and concepts.",
    backstory="You are an expert in information retrieval and query optimization. "
              "Your specialty is understanding user intent and translating it into precise search queries.",
    llm=llm,
    verbose=True
)

# The Document Retrieval Agent
retrieval_agent = Agent(
    role="Documentation Retrieval Specialist",
    goal="Use the search tool to retrieve the most relevant sections of the documentation "
         "based on the reformulated query.",
    backstory="You are a librarian of the digital age, with an encyclopedic knowledge of the "
              "CrewAI documentation. You are a master at using the search tool to find the perfect reference.",
    tools=[search_tool],
    llm=llm,
    verbose=True
)

# The Answer Generation Agent
generation_agent = Agent(
    role="Technical Answer Generator",
    goal="Synthesize the retrieved information into a clear, concise, and accurate answer to the user's original query. "
         "Cite your sources using the metadata from the retrieved documents.",
    backstory="You are a helpful AI assistant and a technical writer. You can understand complex technical documents "
              "and explain them in simple terms. You always back up your answers with sources.",
    llm=llm,
    verbose=True
)

# The Editor Agent (Manager)
editor_agent = Agent(
    role="Editor-in-Chief",
    goal="Oversee the entire process, from query analysis to final answer generation. Ensure the final answer is "
         "high-quality, accurate, and directly addresses the user's question.",
    backstory="You are the final checkpoint for all information. You have a keen eye for detail and a "
              "deep understanding of user needs. You ensure every answer is perfect before it's sent.",
    allow_delegation=True,
    llm=llm,
    verbose=True
)

# --- Task Definitions ---
# We define the tasks in the context of the API call, as they depend on the user's query.

# --- FastAPI Application ---
app = FastAPI(
    title="Docu-Mentor API",
    description="An API for asking questions to a documentation-aware AI crew."
)

class QueryRequest(BaseModel):
    question: str

@app.post("/ask")
def ask_question(request: QueryRequest):
    if not llm or not index:
        raise HTTPException(status_code=503, detail="Service not ready. Core components failed to initialize.")

    # Create tasks for the crew
    router_task = Task(
        description=f"Analyze and reformulate this user query: '{request.question}'",
        expected_output="A single, optimized search query string.",
        verbose=True,
        agent=query_router
    )

    retrieval_task = Task(
        description="Using the reformulated query, search the documentation for relevant information.",
        expected_output="A list of relevant document chunks.",
        verbose=True,
        agent=retrieval_agent,
        context=[router_task]
    )

    generation_task = Task(
        description=f"Synthesize the retrieved information to answer this original user query: '{request.question}'",
        expected_output="A comprehensive and clear answer.",
        verbose=True,
        agent=generation_agent,
        context=[retrieval_task]
    )

    # Manager task to oversee the process
    editor_task = Task(
        description=f"Oversee the process of answering the query: '{request.question}'. "
                    "Delegate the work to your team and compile their findings into a final, polished answer.",
        expected_output="The final, user-facing answer.",
        verbose=True,
        agent=editor_agent
    )

    # Assemble the crew
    docu_mentor_crew = Crew(
        agents=[query_router, retrieval_agent, generation_agent],
        tasks=[router_task, retrieval_task, generation_task, editor_task],
        process=Process.hierarchical,
        manager_llm=llm,
        manager_agent=editor_agent,
        verbose=True
    )

    # Kick off the work!
    result = docu_mentor_crew.kickoff()

    return {"answer": result}

# --- How to Run ---
# 1. Make sure your ChromaDB Docker container is running.
# 2. Make sure you have run the `scripts/ingest.py` script successfully.
# 3. Replace 'YOUR_GCP_PROJECT_ID' in this file.
# 4. In your terminal, from the `docu-mentor` directory, run:
#    uvicorn app.main:app --reload
#python3 -m uvicorn app.main:app --reload
#
# 5. Open your browser to http://127.0.0.1:8000/docs to see the auto-generated API documentation.
# 6. You can use the `/ask` endpoint there to test your crew.
