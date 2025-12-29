# retrieval_simple.py - Simple text-based retrieval without faiss
import os
import json
from typing import List, Tuple
from embeddings import get_embedding
from config import TOP_K

# Simple in-memory storage for chunks
_chunks_data = None

def _load_text_data():
    """Load text data from data directory."""
    global _chunks_data
    if _chunks_data is None:
        _chunks_data = []
        data_dir = "data"
        
        # Load all text files from data directory
        if os.path.exists(data_dir):
            for filename in os.listdir(data_dir):
                if filename.endswith('.txt'):
                    filepath = os.path.join(data_dir, filename)
                    try:
                        with open(filepath, 'r', encoding='utf-8') as f:
                            content = f.read().strip()
                            if content:
                                # Split content into chunks (simple approach)
                                chunks = content.split('\n\n')  # Split by double newlines
                                for i, chunk in enumerate(chunks):
                                    chunk = chunk.strip()
                                    if len(chunk) > 50:  # Only keep substantial chunks
                                        _chunks_data.append({
                                            'text': chunk,
                                            'source': filename,
                                            'chunk_id': f"{filename}_{i}"
                                        })
                    except Exception as e:
                        print(f"Error loading {filepath}: {e}")
        
        print(f"Loaded {len(_chunks_data)} chunks from data directory")
    
    return _chunks_data

def simple_text_similarity(query: str, text: str) -> float:
    """Simple text similarity based on word overlap."""
    query_words = set(query.lower().split())
    text_words = set(text.lower().split())
    
    if not query_words or not text_words:
        return 0.0
    
    intersection = query_words.intersection(text_words)
    union = query_words.union(text_words)
    
    # Jaccard similarity
    return len(intersection) / len(union) if union else 0.0

def retrieve_top_k(query: str, top_k: int = TOP_K) -> List[Tuple[float, dict]]:
    """Retrieve top-k most relevant chunks using simple text similarity."""
    chunks = _load_text_data()
    
    if not chunks:
        return []
    
    # Calculate similarity scores
    scored_chunks = []
    for chunk in chunks:
        score = simple_text_similarity(query, chunk['text'])
        scored_chunks.append((score, chunk))
    
    # Sort by score (descending) and return top-k
    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    return scored_chunks[:top_k]