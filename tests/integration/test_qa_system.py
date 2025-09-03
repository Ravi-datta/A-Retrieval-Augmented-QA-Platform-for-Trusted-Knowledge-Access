"""Integration tests for the QA system."""

import pytest
import tempfile
import os
from pathlib import Path

from askanything.ingest.ingester import DocumentIngester
from askanything.qa.qa_system import QASystem
from askanything.ingest.indexer import Indexer
from askanything.ingest.embedder import Embedder
from askanything.qa.retriever import Retriever
from askanything.qa.reader import Reader
from askanything.qa.generator import Generator


class TestQASystemIntegration:
    """Integration tests for the QA system."""
    
    @pytest.fixture
    def sample_documents(self):
        """Create sample documents for testing."""
        docs_dir = tempfile.mkdtemp()
        
        # Create a sample markdown document
        md_content = """
# AskAnything System

AskAnything is a retrieval-augmented question answering system that combines semantic search with extractive and generative AI.

## Features

- **Multi-format Document Support**: Markdown, HTML, PDF ingestion
- **Intelligent Chunking**: 512-token passages with overlap
- **Semantic Search**: Sentence-BERT embeddings with FAISS
- **Extractive QA**: RoBERTa-based span selection
- **Generative Synthesis**: T5-based answer generation

## Architecture

The system uses a three-stage pipeline:
1. Document ingestion and indexing
2. Semantic retrieval of relevant chunks
3. Answer generation using extractive or generative methods
"""
        
        with open(os.path.join(docs_dir, "system_overview.md"), "w") as f:
            f.write(md_content)
        
        return docs_dir
    
    @pytest.fixture
    def qa_system(self, sample_documents):
        """Create a QA system with sample documents."""
        # Create temporary index directory
        index_dir = tempfile.mkdtemp()
        
        try:
            # Ingest documents
            ingester = DocumentIngester(
                chunk_size=100,  # Small chunks for testing
                overlap=10,
                embedding_model="all-MiniLM-L6-v2"
            )
            
            stats = ingester.ingest(
                input_path=sample_documents,
                output_path=index_dir
            )
            
            assert stats['status'] == 'success'
            assert stats['total_chunks'] > 0
            
            # Create QA system components
            embedder = Embedder(model_name="all-MiniLM-L6-v2")
            embedding_dim = embedder.get_embedding_dimension()
            
            indexer = Indexer(embedding_dim=embedding_dim)
            indexer.load(index_dir)
            
            retriever = Retriever(
                indexer=indexer,
                embedder=embedder,
                k=3,
                score_threshold=0.3
            )
            
            reader = Reader(
                model_name="deepset/roberta-base-squad2"
            )
            
            # Create QA system
            qa_system = QASystem(
                retriever=retriever,
                reader=reader,
                use_extractive=True,
                use_generative=False  # Skip generative for faster tests
            )
            
            yield qa_system
            
        finally:
            # Cleanup
            import shutil
            shutil.rmtree(index_dir, ignore_errors=True)
    
    def test_qa_system_initialization(self, qa_system):
        """Test QA system initialization."""
        assert qa_system is not None
        assert qa_system.use_extractive is True
        assert qa_system.reader is not None
        assert qa_system.retriever is not None
    
    def test_simple_question(self, qa_system):
        """Test answering a simple question."""
        question = "What is AskAnything?"
        
        answer = qa_system.ask(question)
        
        assert answer is not None
        assert answer.answer != ""
        assert answer.confidence > 0
        assert answer.answer_type == "extractive"
        assert len(answer.sources) > 0
    
    def test_feature_question(self, qa_system):
        """Test asking about system features."""
        question = "What are the main features of AskAnything?"
        
        answer = qa_system.ask(question)
        
        assert answer is not None
        assert answer.answer != ""
        assert "multi-format" in answer.answer.lower() or "markdown" in answer.answer.lower()
    
    def test_architecture_question(self, qa_system):
        """Test asking about system architecture."""
        question = "How does the system work?"
        
        answer = qa_system.ask(question)
        
        assert answer is not None
        assert answer.answer != ""
        assert answer.confidence > 0
    
    def test_no_answer_found(self, qa_system):
        """Test handling of questions with no answer."""
        question = "What is the capital of Mars?"
        
        answer = qa_system.ask(question)
        
        # Should return None or empty answer
        if answer is not None:
            assert answer.answer == "" or answer.confidence < 0.1
    
    def test_confidence_threshold(self, qa_system):
        """Test confidence threshold filtering."""
        question = "What is AskAnything?"
        
        # Test with high threshold
        answer_high = qa_system.ask(question, confidence_threshold=0.9)
        
        # Test with low threshold
        answer_low = qa_system.ask(question, confidence_threshold=0.1)
        
        # High threshold should be more restrictive
        if answer_high is not None and answer_low is not None:
            assert answer_high.confidence >= 0.9
            assert answer_low.confidence >= 0.1
    
    def test_max_sources(self, qa_system):
        """Test max_sources parameter."""
        question = "What is AskAnything?"
        
        answer = qa_system.ask(question, max_sources=2)
        
        assert answer is not None
        assert len(answer.sources) <= 2
    
    def test_system_info(self, qa_system):
        """Test getting system information."""
        info = qa_system.get_system_info()
        
        assert 'use_extractive' in info
        assert 'use_generative' in info
        assert 'index_stats' in info
        assert info['use_extractive'] is True
