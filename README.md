# AskAnything - Retrieval-Augmented QA System

A powerful question-answering system that combines semantic search with extractive and generative AI to provide accurate, source-cited answers from your document corpus.

## Architecture

```mermaid
graph TB
    subgraph "Document Ingestion"
        A[Markdown/HTML/PDF] --> B[Text Extraction]
        B --> C[Chunking with Overlap]
        C --> D[Sentence-BERT Embeddings]
        D --> E[FAISS Vector Store]
    end
    
    subgraph "Question Answering"
        F[User Question] --> G[Semantic Search k=5]
        G --> H[BM25 Fallback]
        H --> I[Context Retrieval]
        I --> J[Extractive QA Model]
        J --> K[Generative Synthesis]
        K --> L[Answer + Sources]
    end
    
    subgraph "API Layer"
        M[FastAPI Server] --> N[POST /ask]
        N --> O[Response Caching]
        O --> P[Structured Logging]
    end
    
    E --> G
    I --> J
    L --> M
```

## Features

- **Multi-format Document Support**: Markdown, HTML, PDF ingestion
- **Intelligent Chunking**: 512-token passages with overlap for context preservation
- **Semantic Search**: Sentence-BERT embeddings with FAISS vector store
- **Hybrid Retrieval**: Semantic similarity + BM25 fallback
- **Extractive QA**: RoBERTa-based span selection from retrieved passages
- **Generative Synthesis**: T5-based answer generation with source citation
- **RESTful API**: FastAPI with caching and structured logging
- **Evaluation Framework**: EM/F1 metrics on gold standard datasets
- **Docker Deployment**: Complete containerization with persistence

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Ingest Documents

```bash
python -m askanything.ingest --path docs/ --output index/
```

### 3. Start API Server

```bash
python -m askanything.api.main
```

### 4. Ask Questions

```bash
curl -X POST "http://localhost:8000/ask" \
     -H "Content-Type: application/json" \
     -d '{"question": "What is the main topic of the document?"}'
```

## API Reference

### POST /ask

**Request:**
```json
{
  "question": "What are the key features of this system?",
  "max_sources": 3,
  "confidence_threshold": 0.7
}
```

**Response:**
```json
{
  "answer": "The system provides semantic search with FAISS vector store, extractive QA using RoBERTa, and generative synthesis with T5. Key features include multi-format document support, intelligent chunking with overlap, and hybrid retrieval combining semantic similarity with BM25 fallback.",
  "confidence": 0.85,
  "sources": [
    {
      "content": "The system combines semantic search with extractive and generative AI...",
      "metadata": {
        "source": "docs/features.md",
        "chunk_id": "chunk_001",
        "start_pos": 120,
        "end_pos": 280
      }
    }
  ],
  "retrieval_time_ms": 45,
  "qa_time_ms": 120
}
```

## Docker Deployment

### Build and Run

```bash
# Build the image
docker build -t askanything .

# Run with docker-compose
docker-compose up -d

# Or run directly
docker run -p 8000:8000 -v $(pwd)/data:/app/data askanything
```

### Docker Compose

```yaml
version: '3.8'
services:
  askanything:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
      - ./index:/app/index
    environment:
      - LOG_LEVEL=INFO
```

## Evaluation

Run evaluation on gold standard dataset:

```bash
python -m askanything.eval.evaluate --gold-set eval/gold.json --results results.json
```

## Limitations & Mitigations

### Limitations
- **Hallucination**: Generative models may produce factually incorrect information
- **Domain Drift**: Performance degrades on out-of-domain questions
- **Context Window**: Limited by model's maximum input length
- **Source Quality**: Answers depend on document quality and relevance

### Mitigations
- **Extractive QA**: Primary answers from exact text spans
- **Source Citation**: Always provide source passages for verification
- **Confidence Scoring**: Filter low-confidence responses
- **Hybrid Retrieval**: Combine semantic and keyword search
- **Evaluation Framework**: Regular performance monitoring

## Development

### Project Structure

```
askanything/
├── ingest/           # Document processing pipeline
├── qa/              # Question answering components
├── api/             # FastAPI server
├── eval/            # Evaluation framework
├── infra/           # Docker and deployment
├── tests/           # Unit and integration tests
└── docs/            # Documentation
```

### Running Tests

```bash
# Unit tests
pytest tests/unit/

# Integration tests
pytest tests/integration/

# All tests with coverage
pytest --cov=askanything tests/
```

### Code Quality

```bash
# Linting
flake8 askanything/
black askanything/
isort askanything/

# Type checking
mypy askanything/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

MIT License - see LICENSE file for details.
