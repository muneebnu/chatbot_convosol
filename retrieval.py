# retrieval.py - Query Embedding & Search
# Uses FAISS and local sentence-transformers for query embeddings
import pickle
import numpy as np
import faiss
from embeddings import get_embedding
from config import TOP_K
import os

# Lazy-loaded FAISS index and chunks
_index = None
_chunks = None

def _load_faiss_data():
    """Lazy load FAISS index and chunks."""
    global _index, _chunks
    if _index is None:
        try:
            # Load FAISS index
            _index = faiss.read_index("db/index.faiss")
            # Load chunks data
            with open("db/chunks.pkl", "rb") as f:
                _chunks = pickle.load(f)
        except Exception as e:
            raise RuntimeError(f"Failed to load FAISS data: {e}")
    return _index, _chunks

def retrieve_top_k(query, top_k=TOP_K):
    """Get the query embedding using local model and retrieve top-k chunks relevant to the query using FAISS."""
    # Get query embedding from local model
    embedding = get_embedding(query, task_type="retrieval_query")
    
    # Load FAISS index and chunks
    index, chunks = _load_faiss_data()
    
    # Convert embedding to numpy array and reshape for FAISS
    query_vector = np.array(embedding, dtype=np.float32).reshape(1, -1)
    
    # Search FAISS index
    scores, indices = index.search(query_vector, top_k)
    
    # Format results
    formatted_results = []
    for i in range(len(indices[0])):
        if indices[0][i] != -1:  # Valid result
            chunk_idx = indices[0][i]
            score = float(scores[0][i])
            chunk = chunks[chunk_idx]
            formatted_results.append((score, chunk))
    
    return formatted_results
