"""Vector indexing and storage using FAISS."""

import numpy as np
import faiss
import pickle
import json
from typing import List, Dict, Any, Optional, Tuple
import logging
from pathlib import Path
from dataclasses import dataclass, asdict

from .chunker import Chunk

logger = logging.getLogger(__name__)


@dataclass
class IndexedChunk:
    """Represents a chunk with its embedding and metadata."""
    chunk_id: str
    content: str
    embedding: np.ndarray
    metadata: Dict[str, Any]
    source: str


class Indexer:
    """Manages FAISS index for vector similarity search."""
    
    def __init__(
        self,
        embedding_dim: int,
        index_type: str = "flat",
        normalize: bool = True,
        use_gpu: bool = False
    ):
        """
        Initialize the indexer.
        
        Args:
            embedding_dim: Dimension of the embeddings
            index_type: Type of FAISS index ('flat', 'ivf', 'hnsw')
            normalize: Whether embeddings are normalized
            use_gpu: Whether to use GPU acceleration
        """
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        self.normalize = normalize
        self.use_gpu = use_gpu
        
        # Initialize FAISS index
        self.index = self._create_index()
        
        # Store chunk metadata separately
        self.chunks: List[IndexedChunk] = []
        
        logger.info(f"Initialized {index_type} index with dimension {embedding_dim}")
    
    def _create_index(self) -> faiss.Index:
        """Create FAISS index based on configuration."""
        if self.index_type == "flat":
            index = faiss.IndexFlatIP(self.embedding_dim)
        elif self.index_type == "ivf":
            # IVF index with 100 clusters
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, 100)
        elif self.index_type == "hnsw":
            # HNSW index for approximate search
            index = faiss.IndexHNSWFlat(self.embedding_dim, 32)  # 32 neighbors
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")
        
        if self.use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
            logger.info("Using GPU acceleration")
        
        return index
    
    def add_chunks(self, chunks: List[Chunk], embeddings: np.ndarray):
        """
        Add chunks and their embeddings to the index.
        
        Args:
            chunks: List of Chunk objects
            embeddings: numpy array of embeddings
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")
        
        # Convert embeddings to float32 if needed
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        
        # Add to FAISS index
        self.index.add(embeddings)
        
        # Store chunk metadata
        for chunk, embedding in zip(chunks, embeddings):
            indexed_chunk = IndexedChunk(
                chunk_id=chunk.id,
                content=chunk.content,
                embedding=embedding,
                metadata=chunk.metadata,
                source=chunk.source
            )
            self.chunks.append(indexed_chunk)
        
        logger.info(f"Added {len(chunks)} chunks to index")
    
    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        score_threshold: Optional[float] = None
    ) -> List[Tuple[IndexedChunk, float]]:
        """
        Search for similar chunks.
        
        Args:
            query_embedding: Query embedding
            k: Number of results to return
            score_threshold: Minimum similarity score
            
        Returns:
            List of (chunk, score) tuples
        """
        if self.index.ntotal == 0:
            return []
        
        # Ensure query embedding is float32
        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype(np.float32)
        
        # Reshape if needed
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Search
        scores, indices = self.index.search(query_embedding, k)
        
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx == -1:  # Invalid index
                continue
            
            if score_threshold and score < score_threshold:
                continue
            
            chunk = self.chunks[idx]
            results.append((chunk, float(score)))
        
        return results
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[IndexedChunk]:
        """Get a chunk by its ID."""
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        return None
    
    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        return {
            'total_chunks': len(self.chunks),
            'index_size': self.index.ntotal,
            'embedding_dim': self.embedding_dim,
            'index_type': self.index_type,
            'normalize': self.normalize
        }
    
    def save(self, directory: str):
        """Save index and metadata to disk."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        index_path = directory / "faiss.index"
        faiss.write_index(self.index, str(index_path))
        
        # Save chunk metadata
        metadata_path = directory / "chunks.json"
        chunks_data = [asdict(chunk) for chunk in self.chunks]
        
        # Convert numpy arrays to lists for JSON serialization
        for chunk_data in chunks_data:
            chunk_data['embedding'] = chunk_data['embedding'].tolist()
        
        with open(metadata_path, 'w') as f:
            json.dump(chunks_data, f, indent=2)
        
        # Save configuration
        config_path = directory / "config.json"
        config = {
            'embedding_dim': self.embedding_dim,
            'index_type': self.index_type,
            'normalize': self.normalize,
            'use_gpu': self.use_gpu
        }
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Index saved to {directory}")
    
    def load(self, directory: str):
        """Load index and metadata from disk."""
        directory = Path(directory)
        
        # Load configuration
        config_path = directory / "config.json"
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Recreate index
        self.embedding_dim = config['embedding_dim']
        self.index_type = config['index_type']
        self.normalize = config['normalize']
        self.use_gpu = config['use_gpu']
        
        self.index = self._create_index()
        
        # Load FAISS index
        index_path = directory / "faiss.index"
        self.index = faiss.read_index(str(index_path))
        
        # Load chunk metadata
        metadata_path = directory / "chunks.json"
        with open(metadata_path, 'r') as f:
            chunks_data = json.load(f)
        
        self.chunks = []
        for chunk_data in chunks_data:
            # Convert embedding back to numpy array
            chunk_data['embedding'] = np.array(chunk_data['embedding'], dtype=np.float32)
            self.chunks.append(IndexedChunk(**chunk_data))
        
        logger.info(f"Index loaded from {directory}")


class HybridIndexer(Indexer):
    """Indexer with additional BM25 support for hybrid search."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bm25_index = None  # Will be initialized when needed
    
    def setup_bm25(self, chunks: List[Chunk]):
        """Setup BM25 index for keyword search."""
        try:
            from whoosh.fields import Schema, TEXT, ID
            from whoosh.index import create_in
            from whoosh.qparser import QueryParser
            from whoosh.analysis import StandardAnalyzer
            
            # Create schema
            schema = Schema(
                chunk_id=ID(stored=True),
                content=TEXT(stored=True, analyzer=StandardAnalyzer()),
                source=ID(stored=True)
            )
            
            # Create index
            import tempfile
            temp_dir = tempfile.mkdtemp()
            self.bm25_index = create_in(temp_dir, schema)
            
            # Add documents
            writer = self.bm25_index.writer()
            for chunk in chunks:
                writer.add_document(
                    chunk_id=chunk.id,
                    content=chunk.content,
                    source=chunk.source
                )
            writer.commit()
            
            logger.info("BM25 index created")
            
        except ImportError:
            logger.warning("Whoosh not available, BM25 search disabled")
            self.bm25_index = None
    
    def hybrid_search(
        self,
        query: str,
        query_embedding: np.ndarray,
        k: int = 5,
        semantic_weight: float = 0.7
    ) -> List[Tuple[IndexedChunk, float]]:
        """
        Perform hybrid search combining semantic and keyword search.
        
        Args:
            query: Text query for BM25
            query_embedding: Query embedding for semantic search
            k: Number of results
            semantic_weight: Weight for semantic search (0-1)
            
        Returns:
            List of (chunk, combined_score) tuples
        """
        # Semantic search
        semantic_results = self.search(query_embedding, k * 2)
        
        # BM25 search
        bm25_results = []
        if self.bm25_index:
            try:
                from whoosh.qparser import QueryParser
                
                searcher = self.bm25_index.searcher()
                qp = QueryParser("content", self.bm25_index.schema)
                q = qp.parse(query)
                
                bm25_docs = searcher.search(q, limit=k * 2)
                
                for doc in bm25_docs:
                    chunk = self.get_chunk_by_id(doc['chunk_id'])
                    if chunk:
                        bm25_results.append((chunk, doc.score))
                
                searcher.close()
                
            except Exception as e:
                logger.error(f"BM25 search error: {e}")
        
        # Combine results
        combined_scores = {}
        
        # Add semantic scores
        for chunk, score in semantic_results:
            combined_scores[chunk.chunk_id] = semantic_weight * score
        
        # Add BM25 scores
        if bm25_results:
            max_bm25_score = max(score for _, score in bm25_results) if bm25_results else 1.0
            for chunk, score in bm25_results:
                normalized_score = score / max_bm25_score
                if chunk.chunk_id in combined_scores:
                    combined_scores[chunk.chunk_id] += (1 - semantic_weight) * normalized_score
                else:
                    combined_scores[chunk.chunk_id] = (1 - semantic_weight) * normalized_score
        
        # Sort by combined score
        results = []
        for chunk_id, score in sorted(combined_scores.items(), key=lambda x: x[1], reverse=True):
            chunk = self.get_chunk_by_id(chunk_id)
            if chunk:
                results.append((chunk, score))
                if len(results) >= k:
                    break
        
        return results
