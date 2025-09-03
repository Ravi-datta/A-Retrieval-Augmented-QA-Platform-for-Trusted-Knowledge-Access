"""Extractive question answering using RoBERTa-based models."""

import time
from typing import List, Dict, Any, Optional, Tuple
import logging
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, pipeline
import numpy as np
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class AnswerSpan:
    """Represents an answer span with metadata."""
    text: str
    start: int
    end: int
    score: float
    context: str
    source: str


class Reader:
    """Extractive question answering using transformer models."""
    
    def __init__(
        self,
        model_name: str = "deepset/roberta-base-squad2",
        device: Optional[str] = None,
        max_length: int = 512,
        stride: int = 128,
        return_all_scores: bool = False
    ):
        """
        Initialize the reader.
        
        Args:
            model_name: HuggingFace model name for QA
            device: Device to use ('cpu', 'cuda', or None for auto)
            max_length: Maximum sequence length
            stride: Stride for sliding window
            return_all_scores: Whether to return scores for all spans
        """
        self.model_name = model_name
        self.max_length = max_length
        self.stride = stride
        self.return_all_scores = return_all_scores
        
        # Auto-detect device if not specified
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Loading QA model: {model_name} on {self.device}")
        
        try:
            # Initialize the QA pipeline
            self.qa_pipeline = pipeline(
                "question-answering",
                model=model_name,
                device=0 if self.device == "cuda" else -1,
                return_all_scores=return_all_scores
            )
            
            # Load tokenizer for additional processing
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            logger.info("QA model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            # Fallback to a smaller model
            fallback_model = "deepset/roberta-base-squad2"
            logger.info(f"Trying fallback model: {fallback_model}")
            
            self.qa_pipeline = pipeline(
                "question-answering",
                model=fallback_model,
                device=0 if self.device == "cuda" else -1,
                return_all_scores=return_all_scores
            )
            self.tokenizer = AutoTokenizer.from_pretrained(fallback_model)
            self.model_name = fallback_model
    
    def extract_answer(
        self,
        question: str,
        context: str,
        max_answer_length: int = 100,
        handle_impossible: bool = True
    ) -> Optional[AnswerSpan]:
        """
        Extract answer span from context for a given question.
        
        Args:
            question: The question to answer
            context: The context to search in
            max_answer_length: Maximum length of answer span
            handle_impossible: Whether to handle impossible questions
            
        Returns:
            AnswerSpan object or None if no answer found
        """
        if not context.strip():
            return None
        
        try:
            # Use the QA pipeline
            result = self.qa_pipeline(
                question=question,
                context=context,
                max_answer_len=max_answer_length,
                handle_impossible_answer=handle_impossible
            )
            
            # Check if answer was found
            if result['answer'] == '' or result['score'] < 0.1:
                return None
            
            # Create AnswerSpan object
            answer_span = AnswerSpan(
                text=result['answer'],
                start=result['start'],
                end=result['end'],
                score=result['score'],
                context=context,
                source=""  # Will be set by caller
            )
            
            return answer_span
            
        except Exception as e:
            logger.error(f"Error extracting answer: {e}")
            return None
    
    def extract_answers_from_chunks(
        self,
        question: str,
        chunks: List[str],
        sources: List[str],
        max_answers: int = 3,
        min_score: float = 0.3
    ) -> List[AnswerSpan]:
        """
        Extract answers from multiple chunks.
        
        Args:
            question: The question to answer
            chunks: List of context chunks
            sources: List of source identifiers
            max_answers: Maximum number of answers to return
            min_score: Minimum confidence score
            
        Returns:
            List of AnswerSpan objects
        """
        start_time = time.time()
        
        all_answers = []
        
        for chunk, source in zip(chunks, sources):
            answer = self.extract_answer(question, chunk)
            if answer and answer.score >= min_score:
                answer.source = source
                all_answers.append(answer)
        
        # Sort by score and limit
        all_answers.sort(key=lambda x: x.score, reverse=True)
        top_answers = all_answers[:max_answers]
        
        qa_time = (time.time() - start_time) * 1000  # Convert to ms
        logger.info(f"Extracted {len(top_answers)} answers in {qa_time:.2f}ms")
        
        return top_answers
    
    def extract_answers_with_sliding_window(
        self,
        question: str,
        context: str,
        source: str,
        window_size: int = 512,
        stride: Optional[int] = None
    ) -> List[AnswerSpan]:
        """
        Extract answers using sliding window approach for long contexts.
        
        Args:
            question: The question to answer
            context: The context to search in
            source: Source identifier
            window_size: Size of sliding window
            stride: Stride for sliding window (uses default if None)
            
        Returns:
            List of AnswerSpan objects
        """
        if stride is None:
            stride = self.stride
        
        if len(context) <= window_size:
            # Context is short enough, process directly
            answer = self.extract_answer(question, context)
            if answer:
                answer.source = source
                return [answer]
            return []
        
        # Split context into overlapping windows
        windows = []
        for i in range(0, len(context), stride):
            window = context[i:i + window_size]
            if len(window) < 100:  # Skip very short windows
                continue
            windows.append((window, i))
        
        # Extract answers from each window
        all_answers = []
        for window_text, start_offset in windows:
            answer = self.extract_answer(question, window_text)
            if answer:
                # Adjust positions to original context
                answer.start += start_offset
                answer.end += start_offset
                answer.context = context
                answer.source = source
                all_answers.append(answer)
        
        # Remove duplicates and sort by score
        unique_answers = self._deduplicate_answers(all_answers)
        unique_answers.sort(key=lambda x: x.score, reverse=True)
        
        return unique_answers
    
    def _deduplicate_answers(self, answers: List[AnswerSpan]) -> List[AnswerSpan]:
        """Remove duplicate or overlapping answer spans."""
        if not answers:
            return []
        
        # Sort by score (highest first)
        sorted_answers = sorted(answers, key=lambda x: x.score, reverse=True)
        
        unique_answers = []
        for answer in sorted_answers:
            # Check if this answer overlaps significantly with existing ones
            is_duplicate = False
            for existing in unique_answers:
                overlap = self._calculate_overlap(answer, existing)
                if overlap > 0.5:  # More than 50% overlap
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_answers.append(answer)
        
        return unique_answers
    
    def _calculate_overlap(self, span1: AnswerSpan, span2: AnswerSpan) -> float:
        """Calculate overlap between two answer spans."""
        start1, end1 = span1.start, span1.end
        start2, end2 = span2.start, span2.end
        
        # Calculate intersection
        intersection_start = max(start1, start2)
        intersection_end = min(end1, end2)
        
        if intersection_end <= intersection_start:
            return 0.0
        
        intersection_length = intersection_end - intersection_start
        union_length = (end1 - start1) + (end2 - start2) - intersection_length
        
        return intersection_length / union_length if union_length > 0 else 0.0
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            'model_name': self.model_name,
            'device': self.device,
            'max_length': self.max_length,
            'stride': self.stride
        }


class EnsembleReader:
    """Reader that combines multiple QA models for better performance."""
    
    def __init__(self, models: List[Dict[str, Any]]):
        """
        Initialize with multiple QA models.
        
        Args:
            models: List of model configurations
        """
        self.readers = []
        
        for config in models:
            reader = Reader(**config)
            self.readers.append(reader)
        
        logger.info(f"Initialized EnsembleReader with {len(self.readers)} models")
    
    def extract_answer_ensemble(
        self,
        question: str,
        context: str,
        weights: Optional[List[float]] = None
    ) -> Optional[AnswerSpan]:
        """
        Extract answer using ensemble of models.
        
        Args:
            question: The question to answer
            context: The context to search in
            weights: Weights for each model (uses equal weights if None)
            
        Returns:
            AnswerSpan object or None
        """
        if not self.readers:
            return None
        
        if weights is None:
            weights = [1.0 / len(self.readers)] * len(self.readers)
        
        if len(weights) != len(self.readers):
            raise ValueError("Number of weights must match number of models")
        
        # Get answers from all models
        all_answers = []
        for reader, weight in zip(self.readers, weights):
            answer = reader.extract_answer(question, context)
            if answer:
                answer.score *= weight  # Apply weight
                all_answers.append(answer)
        
        if not all_answers:
            return None
        
        # Combine answers (simple approach: take highest weighted score)
        best_answer = max(all_answers, key=lambda x: x.score)
        
        return best_answer
