"""Main document ingestion pipeline."""

import os
import glob
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
from tqdm import tqdm

from .parsers import ParserRegistry
from .chunker import TextChunker, Chunk
from .embedder import Embedder
from .indexer import Indexer

logger = logging.getLogger(__name__)


class DocumentIngester:
    """Main class for ingesting documents into the QA system."""
    
    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 50,
        embedding_model: str = "all-MiniLM-L6-v2",
        index_type: str = "flat",
        use_gpu: bool = False
    ):
        """
        Initialize the document ingester.
        
        Args:
            chunk_size: Size of text chunks in tokens
            overlap: Overlap between chunks in tokens
            embedding_model: Sentence-BERT model name
            index_type: FAISS index type
            use_gpu: Whether to use GPU acceleration
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.embedding_model = embedding_model
        self.index_type = index_type
        self.use_gpu = use_gpu
        
        # Initialize components
        self.parser_registry = ParserRegistry()
        self.chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)
        self.embedder = Embedder(model_name=embedding_model, use_gpu=use_gpu)
        
        # Indexer will be initialized after we know embedding dimension
        self.indexer = None
        
        logger.info(f"Initialized DocumentIngester with chunk_size={chunk_size}, overlap={overlap}")
    
    def _find_documents(self, path: str) -> List[str]:
        """Find all supported documents in the given path."""
        supported_extensions = [
            '*.pdf', '*.md', '*.markdown', '*.html', '*.htm'
        ]
        
        documents = []
        path_obj = Path(path)
        
        if path_obj.is_file():
            # Single file
            if any(path_obj.match(ext) for ext in supported_extensions):
                documents.append(str(path_obj))
        else:
            # Directory - search recursively
            for ext in supported_extensions:
                pattern = str(path_obj / "**" / ext)
                documents.extend(glob.glob(pattern, recursive=True))
        
        logger.info(f"Found {len(documents)} documents in {path}")
        return documents
    
    def _parse_document(self, file_path: str) -> Optional[Dict[str, Any]]:
        """Parse a single document."""
        try:
            return self.parser_registry.parse_file(file_path)
        except Exception as e:
            logger.error(f"Failed to parse {file_path}: {e}")
            return None
    
    def _chunk_document(self, document: Dict[str, Any]) -> List[Chunk]:
        """Chunk a parsed document."""
        return self.chunker.chunk_document(document)
    
    def _embed_chunks(self, chunks: List[Chunk]) -> List[Any]:
        """Generate embeddings for chunks."""
        if not chunks:
            return []
        
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedder.embed_texts(texts)
        
        return embeddings
    
    def ingest(
        self,
        input_path: str,
        output_path: str,
        max_documents: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Ingest documents from input path and save index to output path.
        
        Args:
            input_path: Path to documents (file or directory)
            output_path: Path to save the index
            max_documents: Maximum number of documents to process
            
        Returns:
            Dictionary with ingestion statistics
        """
        logger.info(f"Starting ingestion from {input_path} to {output_path}")
        
        # Find documents
        documents = self._find_documents(input_path)
        if max_documents:
            documents = documents[:max_documents]
        
        if not documents:
            logger.warning("No documents found")
            return {'status': 'no_documents_found'}
        
        # Initialize indexer after we know embedding dimension
        if self.indexer is None:
            embedding_dim = self.embedder.get_embedding_dimension()
            self.indexer = Indexer(
                embedding_dim=embedding_dim,
                index_type=self.index_type,
                use_gpu=self.use_gpu
            )
        
        # Process documents
        all_chunks = []
        processed_docs = 0
        failed_docs = 0
        
        for doc_path in tqdm(documents, desc="Processing documents"):
            try:
                # Parse document
                document = self._parse_document(doc_path)
                if not document:
                    failed_docs += 1
                    continue
                
                # Chunk document
                chunks = self._chunk_document(document)
                all_chunks.extend(chunks)
                
                processed_docs += 1
                logger.debug(f"Processed {doc_path}: {len(chunks)} chunks")
                
            except Exception as e:
                logger.error(f"Failed to process {doc_path}: {e}")
                failed_docs += 1
        
        if not all_chunks:
            logger.warning("No chunks created from documents")
            return {'status': 'no_chunks_created'}
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(all_chunks)} chunks")
        embeddings = self._embed_chunks(all_chunks)
        
        # Add to index
        self.indexer.add_chunks(all_chunks, embeddings)
        
        # Save index
        Path(output_path).mkdir(parents=True, exist_ok=True)
        self.indexer.save(output_path)
        
        # Return statistics
        stats = {
            'status': 'success',
            'documents_processed': processed_docs,
            'documents_failed': failed_docs,
            'total_chunks': len(all_chunks),
            'index_stats': self.indexer.get_stats(),
            'output_path': output_path
        }
        
        logger.info(f"Ingestion completed: {stats}")
        return stats
    
    def load_index(self, index_path: str):
        """Load an existing index."""
        if self.indexer is None:
            # Create a temporary indexer to get embedding dimension
            temp_embedder = Embedder(model_name=self.embedding_model)
            embedding_dim = temp_embedder.get_embedding_dimension()
            
            self.indexer = Indexer(
                embedding_dim=embedding_dim,
                index_type=self.index_type,
                use_gpu=self.use_gpu
            )
        
        self.indexer.load(index_path)
        logger.info(f"Loaded index from {index_path}")
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the current index."""
        if self.indexer is None:
            return {'status': 'no_index_loaded'}
        
        return self.indexer.get_stats()


def main():
    """Command-line interface for document ingestion."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Ingest documents into AskAnything")
    parser.add_argument("--path", required=True, help="Path to documents")
    parser.add_argument("--output", required=True, help="Output directory for index")
    parser.add_argument("--chunk-size", type=int, default=512, help="Chunk size in tokens")
    parser.add_argument("--overlap", type=int, default=50, help="Overlap between chunks")
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="Embedding model")
    parser.add_argument("--index-type", default="flat", help="FAISS index type")
    parser.add_argument("--max-docs", type=int, help="Maximum documents to process")
    parser.add_argument("--gpu", action="store_true", help="Use GPU acceleration")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Create ingester and run
    ingester = DocumentIngester(
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        embedding_model=args.model,
        index_type=args.index_type,
        use_gpu=args.gpu
    )
    
    stats = ingester.ingest(
        input_path=args.path,
        output_path=args.output,
        max_documents=args.max_docs
    )
    
    print(f"Ingestion completed: {stats}")


if __name__ == "__main__":
    main()
