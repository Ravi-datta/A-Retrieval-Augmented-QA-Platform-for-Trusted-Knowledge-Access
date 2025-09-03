"""Main question answering system that combines retrieval, reading, and generation."""

import time
from typing import List, Dict, Any, Optional, Union
import logging
from dataclasses import dataclass, asdict

from .retriever import Retriever
from .reader import Reader, AnswerSpan
from .generator import Generator, GeneratedAnswer
from ..ingest.indexer import Indexer
from ..ingest.embedder import Embedder

logger = logging.getLogger(__name__)


@dataclass
class Source:
    """Represents a source with metadata."""
    content: str
    metadata: Dict[str, Any]
    score: float


@dataclass
class QAAnswer:
    """Represents a complete answer with sources and metadata."""
    answer: str
    confidence: float
    sources: List[Source]
    answer_type: str  # 'extractive' or 'generative'
    retrieval_time_ms: float
    qa_time_ms: float
    model_info: Dict[str, Any]


class QASystem:
    """Main question answering system."""
    
    def __init__(
        self,
        retriever: Retriever,
        reader: Optional[Reader] = None,
        generator: Optional[Generator] = None,
        use_extractive: bool = True,
        use_generative: bool = False,
        extractive_threshold: float = 0.3,
        generative_threshold: float = 0.5
    ):
        """
        Initialize the QA system.
        
        Args:
            retriever: Document retriever
            reader: Extractive QA reader (optional)
            generator: Generative QA generator (optional)
            use_extractive: Whether to use extractive QA
            use_generative: Whether to use generative QA
            extractive_threshold: Minimum confidence for extractive answers
            generative_threshold: Minimum confidence for generative answers
        """
        self.retriever = retriever
        self.reader = reader
        self.generator = generator
        self.use_extractive = use_extractive
        self.use_generative = use_generative
        self.extractive_threshold = extractive_threshold
        self.generative_threshold = generative_threshold
        
        # Validate configuration
        if not use_extractive and not use_generative:
            raise ValueError("At least one of extractive or generative QA must be enabled")
        
        if use_extractive and not reader:
            raise ValueError("Reader must be provided when extractive QA is enabled")
        
        if use_generative and not generator:
            raise ValueError("Generator must be provided when generative QA is enabled")
        
        logger.info(f"Initialized QA system: extractive={use_extractive}, generative={use_generative}")
    
    def ask(
        self,
        question: str,
        max_sources: int = 5,
        confidence_threshold: Optional[float] = None,
        answer_type: Optional[str] = None
    ) -> Optional[QAAnswer]:
        """
        Answer a question using the QA system.
        
        Args:
            question: The question to answer
            max_sources: Maximum number of sources to include
            confidence_threshold: Minimum confidence threshold
            answer_type: Preferred answer type ('extractive', 'generative', or None for auto)
            
        Returns:
            QAAnswer object or None if no answer found
        """
        start_time = time.time()
        
        # Retrieve relevant chunks
        retrieval_start = time.time()
        chunks, scores, retrieval_metadata = self.retriever.retrieve(
            question, 
            k=max_sources * 2  # Retrieve more for better coverage
        )
        retrieval_time = (time.time() - retrieval_start) * 1000
        
        if not chunks:
            logger.warning("No relevant chunks found")
            return None
        
        # Prepare sources
        sources = []
        for chunk, score in zip(chunks[:max_sources], scores[:max_sources]):
            source = Source(
                content=chunk.content,
                metadata=chunk.metadata,
                score=score
            )
            sources.append(source)
        
        # Determine answer type
        if answer_type is None:
            answer_type = self._determine_answer_type(question, sources)
        
        # Generate answer
        qa_start = time.time()
        
        if answer_type == "extractive" and self.use_extractive:
            answer = self._extractive_qa(question, sources, confidence_threshold)
        elif answer_type == "generative" and self.use_generative:
            answer = self._generative_qa(question, sources, confidence_threshold)
        else:
            # Try both approaches
            answer = self._hybrid_qa(question, sources, confidence_threshold)
        
        qa_time = (time.time() - qa_start) * 1000
        
        if not answer:
            logger.warning("No answer generated")
            return None
        
        # Create final answer
        qa_answer = QAAnswer(
            answer=answer.text,
            confidence=answer.score,
            sources=sources,
            answer_type=answer_type,
            retrieval_time_ms=retrieval_time,
            qa_time_ms=qa_time,
            model_info=self._get_model_info(answer_type)
        )
        
        total_time = (time.time() - start_time) * 1000
        logger.info(f"Generated {answer_type} answer in {total_time:.2f}ms (confidence: {answer.score:.3f})")
        
        return qa_answer
    
    def _determine_answer_type(self, question: str, sources: List[Source]) -> str:
        """Determine whether to use extractive or generative QA."""
        # Simple heuristic based on question type
        question_lower = question.lower()
        
        # Questions that typically need extractive answers
        extractive_keywords = [
            'what is', 'who is', 'when', 'where', 'how many', 'how much',
            'which', 'what are', 'define', 'explain'
        ]
        
        # Questions that typically need generative answers
        generative_keywords = [
            'why', 'how does', 'compare', 'analyze', 'discuss', 'describe',
            'summarize', 'what are the implications', 'what are the benefits'
        ]
        
        # Count matches
        extractive_matches = sum(1 for keyword in extractive_keywords if keyword in question_lower)
        generative_matches = sum(1 for keyword in generative_keywords if keyword in question_lower)
        
        if generative_matches > extractive_matches and self.use_generative:
            return "generative"
        elif self.use_extractive:
            return "extractive"
        else:
            return "generative" if self.use_generative else "extractive"
    
    def _extractive_qa(
        self,
        question: str,
        sources: List[Source],
        confidence_threshold: Optional[float] = None
    ) -> Optional[AnswerSpan]:
        """Perform extractive question answering."""
        if not self.reader:
            return None
        
        threshold = confidence_threshold or self.extractive_threshold
        
        # Extract answers from each source
        contexts = [source.content for source in sources]
        source_names = [source.metadata.get('source', f'source_{i}') for i, source in enumerate(sources)]
        
        answers = self.reader.extract_answers_from_chunks(
            question=question,
            chunks=contexts,
            sources=source_names,
            max_answers=3,
            min_score=threshold
        )
        
        if not answers:
            return None
        
        # Return the best answer
        best_answer = max(answers, key=lambda x: x.score)
        return best_answer
    
    def _generative_qa(
        self,
        question: str,
        sources: List[Source],
        confidence_threshold: Optional[float] = None
    ) -> Optional[GeneratedAnswer]:
        """Perform generative question answering."""
        if not self.generator:
            return None
        
        threshold = confidence_threshold or self.generative_threshold
        
        # Prepare contexts and sources
        contexts = [source.content for source in sources]
        source_names = [source.metadata.get('source', f'source_{i}') for i, source in enumerate(sources)]
        
        # Generate answer
        answer = self.generator.generate_answer_with_sources(
            question=question,
            contexts=contexts,
            sources=source_names
        )
        
        if not answer or answer.score < threshold:
            return None
        
        return answer
    
    def _hybrid_qa(
        self,
        question: str,
        sources: List[Source],
        confidence_threshold: Optional[float] = None
    ) -> Optional[Union[AnswerSpan, GeneratedAnswer]]:
        """Try both extractive and generative approaches."""
        # Try extractive first
        if self.use_extractive:
            extractive_answer = self._extractive_qa(question, sources, confidence_threshold)
            if extractive_answer and extractive_answer.score >= (confidence_threshold or self.extractive_threshold):
                return extractive_answer
        
        # Try generative if extractive failed or not available
        if self.use_generative:
            generative_answer = self._generative_qa(question, sources, confidence_threshold)
            if generative_answer and generative_answer.score >= (confidence_threshold or self.generative_threshold):
                return generative_answer
        
        return None
    
    def _get_model_info(self, answer_type: str) -> Dict[str, Any]:
        """Get information about the models used."""
        info = {'answer_type': answer_type}
        
        if answer_type == "extractive" and self.reader:
            info.update(self.reader.get_model_info())
        elif answer_type == "generative" and self.generator:
            info.update(self.generator.get_model_info())
        
        return info
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get information about the QA system."""
        info = {
            'use_extractive': self.use_extractive,
            'use_generative': self.use_generative,
            'extractive_threshold': self.extractive_threshold,
            'generative_threshold': self.generative_threshold,
            'index_stats': self.retriever.get_index_stats()
        }
        
        if self.reader:
            info['reader_model'] = self.reader.get_model_info()
        
        if self.generator:
            info['generator_model'] = self.generator.get_model_info()
        
        return info


class CachedQASystem(QASystem):
    """QA system with caching for improved performance."""
    
    def __init__(self, *args, cache_size: int = 1000, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache_size = cache_size
        self.cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
    
    def ask(self, question: str, **kwargs) -> Optional[QAAnswer]:
        """Answer question with caching."""
        # Create cache key
        cache_key = self._create_cache_key(question, kwargs)
        
        # Check cache
        if cache_key in self.cache:
            self.cache_hits += 1
            logger.debug(f"Cache hit for question: {question[:50]}...")
            return self.cache[cache_key]
        
        self.cache_misses += 1
        
        # Generate answer
        answer = super().ask(question, **kwargs)
        
        # Cache the result
        if answer and len(self.cache) < self.cache_size:
            self.cache[cache_key] = answer
        
        return answer
    
    def _create_cache_key(self, question: str, kwargs: Dict[str, Any]) -> str:
        """Create a cache key for the question and parameters."""
        # Sort kwargs for consistent key generation
        sorted_kwargs = sorted(kwargs.items())
        key_parts = [question] + [f"{k}={v}" for k, v in sorted_kwargs]
        return "|".join(key_parts)
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total_requests = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total_requests if total_requests > 0 else 0
        
        return {
            'cache_size': len(self.cache),
            'max_cache_size': self.cache_size,
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'hit_rate': hit_rate
        }
    
    def clear_cache(self):
        """Clear the cache."""
        self.cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0
        logger.info("Cache cleared")
