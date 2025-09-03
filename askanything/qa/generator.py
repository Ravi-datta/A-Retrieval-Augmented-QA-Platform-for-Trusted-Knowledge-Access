"""Generative question answering using T5/BART models."""

import time
from typing import List, Dict, Any, Optional, Tuple
import logging
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class GeneratedAnswer:
    """Represents a generated answer with metadata."""
    text: str
    score: float
    sources: List[str]
    model_name: str


class Generator:
    """Generative question answering using sequence-to-sequence models."""
    
    def __init__(
        self,
        model_name: str = "google/flan-t5-small",
        device: Optional[str] = None,
        max_length: int = 512,
        temperature: float = 0.7,
        do_sample: bool = True
    ):
        """
        Initialize the generator.
        
        Args:
            model_name: HuggingFace model name for text generation
            device: Device to use ('cpu', 'cuda', or None for auto)
            max_length: Maximum output length
            temperature: Sampling temperature
            do_sample: Whether to use sampling
        """
        self.model_name = model_name
        self.max_length = max_length
        self.temperature = temperature
        self.do_sample = do_sample
        
        # Auto-detect device if not specified
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Loading generation model: {model_name} on {self.device}")
        
        try:
            # Initialize the text generation pipeline
            self.generator = pipeline(
                "text2text-generation",
                model=model_name,
                device=0 if self.device == "cuda" else -1,
                max_length=max_length,
                temperature=temperature,
                do_sample=do_sample
            )
            
            # Load tokenizer for additional processing
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            logger.info("Generation model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            # Fallback to a smaller model
            fallback_model = "google/flan-t5-small"
            logger.info(f"Trying fallback model: {fallback_model}")
            
            self.generator = pipeline(
                "text2text-generation",
                model=fallback_model,
                device=0 if self.device == "cuda" else -1,
                max_length=max_length,
                temperature=temperature,
                do_sample=do_sample
            )
            self.tokenizer = AutoTokenizer.from_pretrained(fallback_model)
            self.model_name = fallback_model
    
    def generate_answer(
        self,
        question: str,
        context: str,
        prompt_template: Optional[str] = None
    ) -> Optional[GeneratedAnswer]:
        """
        Generate an answer for a question given context.
        
        Args:
            question: The question to answer
            context: The context to use for generation
            prompt_template: Custom prompt template
            
        Returns:
            GeneratedAnswer object or None if generation fails
        """
        if not context.strip():
            return None
        
        try:
            # Create input prompt
            if prompt_template:
                input_text = prompt_template.format(question=question, context=context)
            else:
                input_text = self._create_default_prompt(question, context)
            
            # Generate answer
            result = self.generator(input_text)
            
            if not result or not result[0]['generated_text']:
                return None
            
            generated_text = result[0]['generated_text'].strip()
            
            # Create GeneratedAnswer object
            answer = GeneratedAnswer(
                text=generated_text,
                score=result[0].get('score', 0.0),
                sources=[],  # Will be set by caller
                model_name=self.model_name
            )
            
            return answer
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return None
    
    def _create_default_prompt(self, question: str, context: str) -> str:
        """Create a default prompt for the model."""
        # Different models may need different prompt formats
        if "t5" in self.model_name.lower():
            return f"Question: {question}\nContext: {context}\nAnswer:"
        elif "bart" in self.model_name.lower():
            return f"Question: {question}\nContext: {context}\nAnswer:"
        else:
            # Generic format
            return f"Based on the following context, answer the question.\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:"
    
    def generate_answer_with_sources(
        self,
        question: str,
        contexts: List[str],
        sources: List[str],
        max_context_length: int = 2000
    ) -> Optional[GeneratedAnswer]:
        """
        Generate answer from multiple contexts with source tracking.
        
        Args:
            question: The question to answer
            contexts: List of context chunks
            sources: List of source identifiers
            max_context_length: Maximum total context length
            
        Returns:
            GeneratedAnswer object or None
        """
        if not contexts:
            return None
        
        # Combine contexts, respecting length limit
        combined_context = self._combine_contexts(contexts, max_context_length)
        
        # Generate answer
        answer = self.generate_answer(question, combined_context)
        
        if answer:
            # Track which sources were used
            used_sources = self._identify_used_sources(answer.text, contexts, sources)
            answer.sources = used_sources
        
        return answer
    
    def _combine_contexts(
        self,
        contexts: List[str],
        max_length: int
    ) -> str:
        """Combine multiple contexts while respecting length limit."""
        combined = ""
        
        for context in contexts:
            if len(combined) + len(context) + 2 <= max_length:
                if combined:
                    combined += "\n\n"
                combined += context
            else:
                break
        
        return combined
    
    def _identify_used_sources(
        self,
        answer: str,
        contexts: List[str],
        sources: List[str]
    ) -> List[str]:
        """Identify which sources were likely used in the answer."""
        used_sources = []
        
        # Simple heuristic: check if key phrases from contexts appear in answer
        for context, source in zip(contexts, sources):
            # Extract key phrases (simple approach: words longer than 4 chars)
            key_phrases = re.findall(r'\b\w{5,}\b', context.lower())
            
            # Check if any key phrases appear in the answer
            answer_lower = answer.lower()
            matches = sum(1 for phrase in key_phrases if phrase in answer_lower)
            
            # If more than 2 key phrases match, consider this source used
            if matches >= 2:
                used_sources.append(source)
        
        return used_sources
    
    def generate_with_citations(
        self,
        question: str,
        contexts: List[str],
        sources: List[str],
        citation_style: str = "inline"
    ) -> Optional[GeneratedAnswer]:
        """
        Generate answer with explicit citations.
        
        Args:
            question: The question to answer
            contexts: List of context chunks
            sources: List of source identifiers
            citation_style: Style of citations ('inline', 'footnote', 'brackets')
            
        Returns:
            GeneratedAnswer object or None
        """
        if not contexts:
            return None
        
        # Create prompt with citation instructions
        prompt = self._create_citation_prompt(question, contexts, sources, citation_style)
        
        # Generate answer
        result = self.generator(prompt)
        
        if not result or not result[0]['generated_text']:
            return None
        
        generated_text = result[0]['generated_text'].strip()
        
        # Extract citations
        citations = self._extract_citations(generated_text, citation_style)
        
        answer = GeneratedAnswer(
            text=generated_text,
            score=result[0].get('score', 0.0),
            sources=citations,
            model_name=self.model_name
        )
        
        return answer
    
    def _create_citation_prompt(
        self,
        question: str,
        contexts: List[str],
        sources: List[str],
        citation_style: str
    ) -> str:
        """Create a prompt that instructs the model to include citations."""
        prompt = f"Answer the following question based on the provided sources. Include citations in {citation_style} style.\n\n"
        prompt += f"Question: {question}\n\n"
        prompt += "Sources:\n"
        
        for i, (context, source) in enumerate(zip(contexts, sources), 1):
            prompt += f"[{i}] {source}: {context[:200]}...\n\n"
        
        if citation_style == "inline":
            prompt += "Instructions: Cite sources using [1], [2], etc. within the answer.\n\nAnswer:"
        elif citation_style == "brackets":
            prompt += "Instructions: Cite sources using (source_name) within the answer.\n\nAnswer:"
        else:
            prompt += "Instructions: Include source references in your answer.\n\nAnswer:"
        
        return prompt
    
    def _extract_citations(self, text: str, citation_style: str) -> List[str]:
        """Extract citations from generated text."""
        citations = []
        
        if citation_style == "inline":
            # Extract [1], [2], etc.
            citations = re.findall(r'\[(\d+)\]', text)
        elif citation_style == "brackets":
            # Extract (source_name)
            citations = re.findall(r'\(([^)]+)\)', text)
        
        return citations
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            'model_name': self.model_name,
            'device': self.device,
            'max_length': self.max_length,
            'temperature': self.temperature,
            'do_sample': self.do_sample
        }


class EnsembleGenerator:
    """Generator that combines multiple models for better performance."""
    
    def __init__(self, models: List[Dict[str, Any]]):
        """
        Initialize with multiple generation models.
        
        Args:
            models: List of model configurations
        """
        self.generators = []
        
        for config in models:
            generator = Generator(**config)
            self.generators.append(generator)
        
        logger.info(f"Initialized EnsembleGenerator with {len(self.generators)} models")
    
    def generate_answer_ensemble(
        self,
        question: str,
        context: str,
        weights: Optional[List[float]] = None
    ) -> Optional[GeneratedAnswer]:
        """
        Generate answer using ensemble of models.
        
        Args:
            question: The question to answer
            context: The context to use
            weights: Weights for each model (uses equal weights if None)
            
        Returns:
            GeneratedAnswer object or None
        """
        if not self.generators:
            return None
        
        if weights is None:
            weights = [1.0 / len(self.generators)] * len(self.generators)
        
        if len(weights) != len(self.generators):
            raise ValueError("Number of weights must match number of models")
        
        # Generate answers from all models
        all_answers = []
        for generator, weight in zip(self.generators, weights):
            answer = generator.generate_answer(question, context)
            if answer:
                answer.score *= weight  # Apply weight
                all_answers.append(answer)
        
        if not all_answers:
            return None
        
        # Combine answers (simple approach: take highest weighted score)
        best_answer = max(all_answers, key=lambda x: x.score)
        
        return best_answer
