"""Retrieval component for finding relevant document chunks."""

import time
from typing import List, Dict, Any, Optional, Tuple
import logging
import numpy as np

from ..ingest.indexer import Indexer, IndexedChunk
from ..ingest.embedder import Embedder

logger = logging.getLogger(__name__)


class Retriever:
    """Retrieves relevant document chunks for a given question."""
    
    def __init__(
        self,
        indexer: Indexer,
        embedder: Embedder,
        k: int = 5,
        score_threshold: float = 0.5,
        use_hybrid: bool = False
    ):
        """
        Initialize the retriever.
        
        Args:
            indexer: FAISS indexer for vector search
            embedder: Embedder for generating query embeddings
            k: Number of chunks to retrieve
            score_threshold: Minimum similarity score
            use_hybrid: Whether to use hybrid search (semantic + BM25)
        """
        self.indexer = indexer
        self.embedder = embedder
        self.k = k
        self.score_threshold = score_threshold
        self.use_hybrid = use_hybrid
        
        logger.info(f"Initialized Retriever with k={k}, threshold={score_threshold}")
    
    def retrieve(
        self,
        question: str,
        k: Optional[int] = None,
        score_threshold: Optional[float] = None
    ) -> Tuple[List[IndexedChunk], List[float], Dict[str, Any]]:
        """
        Retrieve relevant chunks for a question.
        
        Args:
            question: The question to retrieve chunks for
            k: Number of chunks to retrieve (overrides default)
            score_threshold: Minimum score threshold (overrides default)
            
        Returns:
            Tuple of (chunks, scores, metadata)
        """
        start_time = time.time()
        
        # Use provided parameters or defaults
        k = k or self.k
        score_threshold = score_threshold or self.score_threshold
        
        # Generate query embedding
        query_embedding = self.embedder.embed_single(question)
        
        # Perform search
        if self.use_hybrid and hasattr(self.indexer, 'hybrid_search'):
            # Use hybrid search if available
            results = self.indexer.hybrid_search(
                query=question,
                query_embedding=query_embedding,
                k=k
            )
        else:
            # Use semantic search only
            results = self.indexer.search(
                query_embedding=query_embedding,
                k=k,
                score_threshold=score_threshold
            )
        
        # Extract chunks and scores
        chunks = [chunk for chunk, score in results]
        scores = [score for chunk, score in results]
        
        # Calculate metadata
        retrieval_time = (time.time() - start_time) * 1000  # Convert to ms
        
        metadata = {
            'retrieval_time_ms': retrieval_time,
            'num_results': len(chunks),
            'search_type': 'hybrid' if self.use_hybrid else 'semantic',
            'query_length': len(question.split())
        }
        
        logger.info(f"Retrieved {len(chunks)} chunks in {retrieval_time:.2f}ms")
        
        return chunks, scores, metadata
    
    def retrieve_with_context(
        self,
        question: str,
        k: Optional[int] = None,
        context_window: int = 2
    ) -> Tuple[List[str], List[float], Dict[str, Any]]:
        """
        Retrieve chunks and combine them into context windows.
        
        Args:
            question: The question to retrieve chunks for
            k: Number of chunks to retrieve
            context_window: Number of adjacent chunks to include
            
        Returns:
            Tuple of (contexts, scores, metadata)
        """
        chunks, scores, metadata = self.retrieve(question, k)
        
        if not chunks:
            return [], [], metadata
        
        # Group chunks by source and create context windows
        contexts = []
        context_scores = []
        
        # Group by source file
        source_groups = {}
        for chunk, score in zip(chunks, scores):
            source = chunk.source
            if source not in source_groups:
                source_groups[source] = []
            source_groups[source].append((chunk, score))
        
        # Create context windows for each source
        for source, chunk_scores in source_groups.items():
            # Sort by chunk ID to maintain order
            chunk_scores.sort(key=lambda x: x[0].chunk_id)
            
            # Create sliding windows
            for i in range(len(chunk_scores)):
                start_idx = max(0, i - context_window)
                end_idx = min(len(chunk_scores), i + context_window + 1)
                
                window_chunks = chunk_scores[start_idx:end_idx]
                window_text = "\n\n".join([chunk.content for chunk, _ in window_chunks])
                window_score = max(score for _, score in window_chunks)
                
                contexts.append(window_text)
                context_scores.append(window_score)
        
        # Sort by score and limit
        sorted_pairs = sorted(zip(contexts, context_scores), key=lambda x: x[1], reverse=True)
        contexts, context_scores = zip(*sorted_pairs) if sorted_pairs else ([], [])
        
        metadata['num_contexts'] = len(contexts)
        
        return list(contexts), list(context_scores), metadata
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[IndexedChunk]:
        """Get a specific chunk by ID."""
        return self.indexer.get_chunk_by_id(chunk_id)
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the underlying index."""
        return self.indexer.get_stats()


class MultiRetriever:
    """Retriever that can use multiple retrieval strategies."""
    
    def __init__(self, retrievers: Dict[str, Retriever]):
        """
        Initialize with multiple retrievers.
        
        Args:
            retrievers: Dict mapping strategy names to Retriever instances
        """
        self.retrievers = retrievers
        self.default_strategy = list(retrievers.keys())[0] if retrievers else None
    
    def retrieve(
        self,
        question: str,
        strategy: Optional[str] = None,
        **kwargs
    ) -> Tuple[List[IndexedChunk], List[float], Dict[str, Any]]:
        """
        Retrieve using a specific strategy.
        
        Args:
            question: The question to retrieve chunks for
            strategy: Strategy name (uses default if not specified)
            **kwargs: Additional arguments for the retriever
            
        Returns:
            Tuple of (chunks, scores, metadata)
        """
        strategy = strategy or self.default_strategy
        if strategy not in self.retrievers:
            raise ValueError(f"Strategy {strategy} not found")
        
        retriever = self.retrievers[strategy]
        return retriever.retrieve(question, **kwargs)
    
    def ensemble_retrieve(
        self,
        question: str,
        strategies: Optional[List[str]] = None,
        weights: Optional[List[float]] = None
    ) -> Tuple[List[IndexedChunk], List[float], Dict[str, Any]]:
        """
        Retrieve using multiple strategies and combine results.
        
        Args:
            question: The question to retrieve chunks for
            strategies: List of strategy names to use
            weights: Weights for each strategy (must sum to 1)
            
        Returns:
            Tuple of (chunks, scores, metadata)
        """
        if strategies is None:
            strategies = list(self.retrievers.keys())
        
        if weights is None:
            weights = [1.0 / len(strategies)] * len(strategies)
        
        if len(strategies) != len(weights):
            raise ValueError("Number of strategies must match number of weights")
        
        # Get results from each strategy
        all_results = {}
        for strategy, weight in zip(strategies, weights):
            chunks, scores, metadata = self.retrieve(question, strategy)
            
            for chunk, score in zip(chunks, scores):
                if chunk.chunk_id not in all_results:
                    all_results[chunk.chunk_id] = {'chunk': chunk, 'score': 0.0}
                all_results[chunk.chunk_id]['score'] += weight * score
        
        # Sort by combined score
        sorted_results = sorted(
            all_results.values(),
            key=lambda x: x['score'],
            reverse=True
        )
        
        chunks = [result['chunk'] for result in sorted_results]
        scores = [result['score'] for result in sorted_results]
        
        metadata = {
            'strategies_used': strategies,
            'weights': weights,
            'num_results': len(chunks)
        }
        
        return chunks, scores, metadata
