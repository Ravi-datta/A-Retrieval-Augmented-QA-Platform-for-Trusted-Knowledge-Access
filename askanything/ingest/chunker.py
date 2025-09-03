"""Text chunking utilities for document processing."""

import re
from typing import List, Dict, Any, Optional
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""
    id: str
    content: str
    start_pos: int
    end_pos: int
    metadata: Dict[str, Any]
    source: str


class TextChunker:
    """Chunks text into overlapping passages for better context preservation."""
    
    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 50,
        min_chunk_size: int = 100,
        separator: str = "\n\n"
    ):
        """
        Initialize the text chunker.
        
        Args:
            chunk_size: Target size of each chunk in tokens
            overlap: Number of tokens to overlap between chunks
            min_chunk_size: Minimum chunk size to avoid tiny fragments
            separator: Text separator to prefer when splitting
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size
        self.separator = separator
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization by whitespace."""
        return text.split()
    
    def _detokenize(self, tokens: List[str]) -> str:
        """Convert tokens back to text."""
        return " ".join(tokens)
    
    def _find_best_split_point(self, tokens: List[str], target_pos: int) -> int:
        """Find the best position to split text, preferring natural boundaries."""
        if target_pos >= len(tokens):
            return len(tokens)
        
        # Look for sentence boundaries near the target position
        text = self._detokenize(tokens)
        
        # Search for sentence endings near target position
        search_start = max(0, target_pos - 50)
        search_end = min(len(tokens), target_pos + 50)
        
        search_text = self._detokenize(tokens[search_start:search_end])
        
        # Look for sentence endings
        sentence_endings = ['.', '!', '?', '\n\n']
        best_pos = target_pos
        
        for ending in sentence_endings:
            if ending in search_text:
                # Find the last occurrence before target
                pos = search_text.rfind(ending, 0, len(search_text) // 2)
                if pos != -1:
                    # Convert back to token position
                    candidate_pos = search_start + len(self._tokenize(search_text[:pos]))
                    if abs(candidate_pos - target_pos) < abs(best_pos - target_pos):
                        best_pos = candidate_pos
        
        return best_pos
    
    def chunk_text(self, text: str, metadata: Dict[str, Any], source: str) -> List[Chunk]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Input text to chunk
            metadata: Document metadata
            source: Source file path
            
        Returns:
            List of Chunk objects
        """
        if not text.strip():
            return []
        
        tokens = self._tokenize(text)
        chunks = []
        chunk_id = 0
        
        start_pos = 0
        
        while start_pos < len(tokens):
            # Calculate end position for this chunk
            end_pos = min(start_pos + self.chunk_size, len(tokens))
            
            # Find best split point
            split_pos = self._find_best_split_point(tokens, end_pos)
            
            # Extract chunk tokens
            chunk_tokens = tokens[start_pos:split_pos]
            
            # Skip if chunk is too small
            if len(chunk_tokens) < self.min_chunk_size and start_pos > 0:
                break
            
            # Create chunk
            chunk_content = self._detokenize(chunk_tokens)
            
            chunk = Chunk(
                id=f"chunk_{chunk_id:03d}",
                content=chunk_content,
                start_pos=start_pos,
                end_pos=split_pos,
                metadata=metadata.copy(),
                source=source
            )
            
            chunks.append(chunk)
            chunk_id += 1
            
            # Calculate next start position with overlap
            next_start = split_pos - self.overlap
            if next_start <= start_pos:  # Prevent infinite loop
                next_start = split_pos
            
            start_pos = next_start
        
        logger.info(f"Created {len(chunks)} chunks from {source}")
        return chunks
    
    def chunk_document(self, document: Dict[str, Any]) -> List[Chunk]:
        """
        Chunk a parsed document.
        
        Args:
            document: Parsed document with 'content' and 'metadata' keys
            
        Returns:
            List of Chunk objects
        """
        return self.chunk_text(
            document['content'],
            document['metadata'],
            document['source']
        )


class SmartChunker(TextChunker):
    """Enhanced chunker with better boundary detection."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.paragraph_pattern = re.compile(r'\n\s*\n')
        self.sentence_pattern = re.compile(r'[.!?]\s+')
    
    def _find_best_split_point(self, tokens: List[str], target_pos: int) -> int:
        """Enhanced split point detection using multiple strategies."""
        if target_pos >= len(tokens):
            return len(tokens)
        
        text = self._detokenize(tokens)
        
        # Strategy 1: Look for paragraph breaks
        search_start = max(0, target_pos - 100)
        search_end = min(len(tokens), target_pos + 100)
        search_text = self._detokenize(tokens[search_start:search_end])
        
        # Find paragraph breaks
        para_matches = list(self.paragraph_pattern.finditer(search_text))
        if para_matches:
            # Find the last paragraph break before target
            for match in reversed(para_matches):
                if match.start() < len(search_text) // 2:
                    candidate_pos = search_start + len(self._tokenize(search_text[:match.start()]))
                    if abs(candidate_pos - target_pos) < 100:
                        return candidate_pos
        
        # Strategy 2: Look for sentence endings
        sent_matches = list(self.sentence_pattern.finditer(search_text))
        if sent_matches:
            # Find the last sentence ending before target
            for match in reversed(sent_matches):
                if match.start() < len(search_text) // 2:
                    candidate_pos = search_start + len(self._tokenize(search_text[:match.start()]))
                    if abs(candidate_pos - target_pos) < 50:
                        return candidate_pos
        
        # Fallback to original strategy
        return super()._find_best_split_point(tokens, target_pos)
