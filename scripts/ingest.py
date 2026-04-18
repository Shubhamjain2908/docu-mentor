import os
import chromadb
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Document
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext
from llama_index.embeddings.vertex import VertexTextEmbedding
from llama_index.core.node_parser import SentenceSplitter
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from google.auth import default

# --- Configuration ---
# You can change this URL to any documentation website
DOCS_URL = "https://docs.crewai.com/"
COLLECTION_NAME = "crewai_docs"
# This should match the GCP project you have configured with `gcloud auth application-default login`
GCP_PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
if not GCP_PROJECT_ID:
    raise ValueError("GOOGLE_CLOUD_PROJECT environment variable must be set. Run: export GOOGLE_CLOUD_PROJECT=your-gcp-project-id")
MODEL_NAME = "text-embedding-005"

# Set environment variables for Google Cloud
os.environ["GOOGLE_CLOUD_PROJECT"] = GCP_PROJECT_ID

# Get default credentials (after setting environment variables)
credentials, project = default()


def scrape_website(url):
    """Scrapes all unique, same-domain pages of a website starting from a base URL."""
    print(f"Starting scrape of {url}...")
    
    # Use a set to store visited URLs to avoid duplicates and infinite loops
    visited = set()
    to_visit = [url]
    docs = []
    
    base_domain = urlparse(url).netloc

    while to_visit:
        current_url = to_visit.pop(0)
        if current_url in visited:
            continue

        try:
            response = requests.get(current_url, timeout=10)
            response.raise_for_status() # Raise an exception for bad status codes
            
            visited.add(current_url)
            print(f"Scraping: {current_url}")

            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract text content - this might need adjustment for specific sites
            # Here, we're targeting a common content container class.
            content_area = soup.find('article') or soup.find('main') or soup.body
            if content_area:
                text = content_area.get_text(separator='\n', strip=True)
                doc = Document(text=text, metadata={'source': current_url})
                docs.append(doc)

            # Find all links on the page and add them to the to_visit list
            for link in soup.find_all('a', href=True):
                href = link['href']
                full_url = urljoin(current_url, href)
                
                # Clean up URL (remove fragments)
                full_url = urlparse(full_url)._replace(fragment="").geturl()

                # Visit only links on the same domain
                if urlparse(full_url).netloc == base_domain and full_url not in visited:
                    to_visit.append(full_url)

        except requests.RequestException as e:
            print(f"Could not fetch {current_url}: {e}")

    print(f"Scrape complete. Found {len(docs)} pages.")
    return docs


def main():
    """Main function to ingest documentation into ChromaDB."""
    print("--- Starting Document Ingestion ---")
    
    # Use Vertex AI Embeddings
    # Make sure you have authenticated with `gcloud auth application-default login`
    embed_model = VertexTextEmbedding(
        model_name=MODEL_NAME,
        project=GCP_PROJECT_ID,
        credentials=credentials
    )

    # Scrape the website to get documents
    documents = scrape_website(DOCS_URL)
    
    if not documents:
        print("No documents were scraped. Exiting.")
        return

    # Initialize ChromaDB client
    # This connects to the Docker container we started
    db = chromadb.HttpClient(host="localhost", port=8000)
    
    # Get or create the collection
    print(f"Checking for collection '{COLLECTION_NAME}'...")
    chroma_collection = db.get_or_create_collection(COLLECTION_NAME)
    print("Collection ready.")

    # Set up the vector store and storage context
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    # Configure the splitter
    splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=100)

    # Create the ingestion pipeline
    print("Creating vector store index...")
    VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        transformations=[splitter],
        show_progress=True,
    )

    print("\n--- Ingestion Complete ---")
    print(f"Successfully ingested {len(documents)} documents into the '{COLLECTION_NAME}' collection.")
    print("You can now query this collection using the Docu-Mentor application.")


if __name__ == "__main__":
    # IMPORTANT: Make sure to set your GCP Project ID in the configuration above.
    if GCP_PROJECT_ID == "YOUR_GCP_PROJECT_ID":
        print("ERROR: Please replace 'YOUR_GCP_PROJECT_ID' in the script before running.")
    else:
        main()

