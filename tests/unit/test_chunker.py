"""Unit tests for the text chunker."""

import pytest
from askanything.ingest.chunker import TextChunker, Chunk


class TestTextChunker:
    """Test cases for TextChunker."""
    
    def test_chunker_initialization(self):
        """Test chunker initialization with default parameters."""
        chunker = TextChunker()
        assert chunker.chunk_size == 512
        assert chunker.overlap == 50
        assert chunker.min_chunk_size == 100
    
    def test_chunker_initialization_custom(self):
        """Test chunker initialization with custom parameters."""
        chunker = TextChunker(chunk_size=256, overlap=25, min_chunk_size=50)
        assert chunker.chunk_size == 256
        assert chunker.overlap == 25
        assert chunker.min_chunk_size == 50
    
    def test_tokenize_detokenize(self):
        """Test tokenization and detokenization."""
        chunker = TextChunker()
        text = "This is a test sentence."
        tokens = chunker._tokenize(text)
        detokenized = chunker._detokenize(tokens)
        assert detokenized == text
    
    def test_chunk_empty_text(self):
        """Test chunking empty text."""
        chunker = TextChunker()
        chunks = chunker.chunk_text("", {}, "test.txt")
        assert len(chunks) == 0
    
    def test_chunk_short_text(self):
        """Test chunking text shorter than chunk size."""
        chunker = TextChunker(chunk_size=100)
        text = "This is a short text that should fit in one chunk."
        metadata = {"source": "test.txt"}
        
        chunks = chunker.chunk_text(text, metadata, "test.txt")
        
        assert len(chunks) == 1
        assert chunks[0].content == text
        assert chunks[0].metadata == metadata
        assert chunks[0].source == "test.txt"
    
    def test_chunk_long_text(self):
        """Test chunking text longer than chunk size."""
        chunker = TextChunker(chunk_size=10, overlap=2)
        text = "This is a longer text that should be split into multiple chunks."
        metadata = {"source": "test.txt"}
        
        chunks = chunker.chunk_text(text, metadata, "test.txt")
        
        assert len(chunks) > 1
        assert all(chunk.metadata == metadata for chunk in chunks)
        assert all(chunk.source == "test.txt" for chunk in chunks)
    
    def test_chunk_document(self):
        """Test chunking a document."""
        chunker = TextChunker(chunk_size=50)
        document = {
            "content": "This is the document content.",
            "metadata": {"title": "Test Document"},
            "source": "test.txt"
        }
        
        chunks = chunker.chunk_document(document)
        
        assert len(chunks) == 1
        assert chunks[0].content == document["content"]
        assert chunks[0].metadata == document["metadata"]
        assert chunks[0].source == document["source"]


class TestSmartChunker:
    """Test cases for SmartChunker."""
    
    def test_smart_chunker_initialization(self):
        """Test smart chunker initialization."""
        from askanything.ingest.chunker import SmartChunker
        chunker = SmartChunker()
        assert hasattr(chunker, 'paragraph_pattern')
        assert hasattr(chunker, 'sentence_pattern')
    
    def test_find_best_split_point_paragraph(self):
        """Test finding split point at paragraph boundaries."""
        from askanything.ingest.chunker import SmartChunker
        chunker = SmartChunker(chunk_size=20)
        
        # Create text with paragraph breaks
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        tokens = chunker._tokenize(text)
        
        # Test split point near paragraph break
        split_point = chunker._find_best_split_point(tokens, 15)
        assert split_point <= len(tokens)
