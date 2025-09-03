# AskAnything System Documentation

## Overview

AskAnything is a powerful retrieval-augmented question answering system that combines semantic search with extractive and generative AI to provide accurate, source-cited answers from your document corpus.

## Key Features

### Document Processing
- **Multi-format Support**: Handles Markdown, HTML, and PDF documents seamlessly
- **Intelligent Chunking**: Splits documents into 512-token passages with overlap for context preservation
- **Metadata Extraction**: Preserves document structure and metadata during processing

### Semantic Search
- **Sentence-BERT Embeddings**: Uses state-of-the-art sentence transformers for semantic understanding
- **FAISS Vector Store**: High-performance similarity search with GPU acceleration support
- **Hybrid Retrieval**: Combines semantic similarity with BM25 keyword search for better results

### Question Answering
- **Extractive QA**: Uses RoBERTa-based models to extract exact answer spans from retrieved passages
- **Generative QA**: T5/BART models synthesize comprehensive answers from multiple sources
- **Source Citation**: Always provides source passages for verification and transparency

## Architecture

The system follows a three-stage pipeline:

1. **Document Ingestion**: Parse, chunk, embed, and index documents
2. **Retrieval**: Find relevant passages using semantic search
3. **Answer Generation**: Extract or generate answers with source citations

## API Endpoints

### POST /ask
Submit questions and receive answers with confidence scores and source citations.

**Request:**
```json
{
  "question": "What are the main features?",
  "max_sources": 3,
  "confidence_threshold": 0.7
}
```

**Response:**
```json
{
  "answer": "The system provides multi-format document support, intelligent chunking, semantic search with FAISS, and extractive/generative QA with source citations.",
  "confidence": 0.85,
  "sources": [...],
  "answer_type": "extractive",
  "retrieval_time_ms": 45,
  "qa_time_ms": 120
}
```

## Deployment

### Docker
```bash
# Build and run
docker build -t askanything .
docker run -p 8000:8000 -v $(pwd)/data:/app/data askanything

# Or use docker-compose
docker-compose up -d
```

### Local Development
```bash
# Install dependencies
pip install -r requirements.txt

# Ingest documents
python -m askanything.ingest --path docs/ --output index/

# Start API server
python -m askanything.api.main
```

## Configuration

### Environment Variables
- `INDEX_PATH`: Path to FAISS index directory
- `EMBEDDING_MODEL`: Sentence-BERT model name (default: all-MiniLM-L6-v2)
- `QA_MODEL`: Extractive QA model (default: deepset/roberta-base-squad2)
- `GENERATION_MODEL`: Generative model (default: google/flan-t5-small)
- `USE_GPU`: Enable GPU acceleration (default: false)

### Model Options
- **Embedding Models**: all-MiniLM-L6-v2, all-mpnet-base-v2, paraphrase-multilingual-MiniLM-L12-v2
- **QA Models**: deepset/roberta-base-squad2, deepset/roberta-large-squad2
- **Generation Models**: google/flan-t5-small, google/flan-t5-base, facebook/bart-large-cnn

## Performance

### Benchmarks
- **Retrieval Speed**: ~50ms for 100k documents
- **QA Speed**: ~120ms per question
- **Memory Usage**: ~2GB for 100k document chunks
- **Accuracy**: 85%+ F1 score on domain-specific datasets

### Optimization Tips
- Use GPU acceleration for faster inference
- Adjust chunk size based on document characteristics
- Tune confidence thresholds for your use case
- Enable caching for frequently asked questions

## Limitations

### Current Limitations
- **Context Window**: Limited by model's maximum input length (typically 512 tokens)
- **Domain Drift**: Performance may degrade on out-of-domain questions
- **Hallucination**: Generative models may produce factually incorrect information
- **Source Quality**: Answers depend on document quality and relevance

### Mitigations
- **Extractive QA**: Primary answers from exact text spans
- **Source Citation**: Always provide source passages for verification
- **Confidence Scoring**: Filter low-confidence responses
- **Hybrid Retrieval**: Combine semantic and keyword search
- **Evaluation Framework**: Regular performance monitoring

## Evaluation

### Metrics
- **Exact Match (EM)**: Perfect answer matches
- **F1 Score**: Word overlap between prediction and ground truth
- **BLEU Score**: N-gram similarity for generative answers
- **Confidence Calibration**: Reliability of confidence scores

### Running Evaluation
```bash
python -m askanything.eval.evaluate \
  --gold-set eval/gold.json \
  --results results.json \
  --index-path index/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

MIT License - see LICENSE file for details.
