"""Text embedding generation using Sentence-BERT."""

import numpy as np
from typing import List, Union, Optional
import logging
from pathlib import Path
import pickle

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import torch

logger = logging.getLogger(__name__)


class Embedder:
    """Generates embeddings for text chunks using Sentence-BERT."""
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
        normalize: bool = True
    ):
        """
        Initialize the embedder.
        
        Args:
            model_name: Sentence-BERT model name
            device: Device to use ('cpu', 'cuda', or None for auto)
            normalize: Whether to normalize embeddings
        """
        self.model_name = model_name
        self.normalize = normalize
        
        # Auto-detect device if not specified
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Loading Sentence-BERT model: {model_name} on {self.device}")
        
        try:
            self.model = SentenceTransformer(model_name, device=self.device)
            logger.info(f"Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            # Fallback to a smaller model
            fallback_model = "all-MiniLM-L6-v2"
            logger.info(f"Trying fallback model: {fallback_model}")
            self.model = SentenceTransformer(fallback_model, device=self.device)
            self.model_name = fallback_model
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            numpy array of embeddings with shape (num_texts, embedding_dim)
        """
        if not texts:
            return np.array([])
        
        try:
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize,
                show_progress_bar=len(texts) > 100
            )
            
            logger.info(f"Generated embeddings for {len(texts)} texts")
            return embeddings
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def embed_single(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text string to embed
            
        Returns:
            numpy array of embedding with shape (embedding_dim,)
        """
        return self.embed_texts([text])[0]
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embeddings."""
        return self.model.get_sentence_embedding_dimension()
    
    def save_model(self, path: str):
        """Save the model to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load a model from disk."""
        self.model = SentenceTransformer(path, device=self.device)
        logger.info(f"Model loaded from {path}")


class BatchEmbedder(Embedder):
    """Enhanced embedder with batch processing and caching."""
    
    def __init__(self, *args, batch_size: int = 32, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = batch_size
        self.cache = {}
    
    def embed_texts_batched(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings in batches for memory efficiency.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            numpy array of embeddings
        """
        if not texts:
            return np.array([])
        
        all_embeddings = []
        
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            batch_embeddings = self.embed_texts(batch)
            all_embeddings.append(batch_embeddings)
        
        return np.vstack(all_embeddings)
    
    def embed_with_cache(self, texts: List[str], cache_key: Optional[str] = None) -> np.ndarray:
        """
        Generate embeddings with optional caching.
        
        Args:
            texts: List of text strings to embed
            cache_key: Optional cache key for storing results
            
        Returns:
            numpy array of embeddings
        """
        if cache_key and cache_key in self.cache:
            logger.info(f"Using cached embeddings for {cache_key}")
            return self.cache[cache_key]
        
        embeddings = self.embed_texts_batched(texts)
        
        if cache_key:
            self.cache[cache_key] = embeddings
            logger.info(f"Cached embeddings for {cache_key}")
        
        return embeddings
    
    def clear_cache(self):
        """Clear the embedding cache."""
        self.cache.clear()
        logger.info("Embedding cache cleared")


class MultiModelEmbedder:
    """Embedder that can use multiple models for different purposes."""
    
    def __init__(self, models: dict):
        """
        Initialize with multiple models.
        
        Args:
            models: Dict mapping model names to model configurations
        """
        self.embedders = {}
        
        for name, config in models.items():
            self.embedders[name] = Embedder(**config)
    
    def embed_with_model(self, texts: List[str], model_name: str) -> np.ndarray:
        """
        Generate embeddings using a specific model.
        
        Args:
            texts: List of text strings to embed
            model_name: Name of the model to use
            
        Returns:
            numpy array of embeddings
        """
        if model_name not in self.embedders:
            raise ValueError(f"Model {model_name} not found")
        
        return self.embedders[model_name].embed_texts(texts)
    
    def get_model_info(self) -> dict:
        """Get information about all available models."""
        info = {}
        for name, embedder in self.embedders.items():
            info[name] = {
                'model_name': embedder.model_name,
                'embedding_dim': embedder.get_embedding_dimension(),
                'device': embedder.device
            }
        return info
