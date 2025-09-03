"""
AskAnything - Retrieval-Augmented QA System

A powerful question-answering system that combines semantic search 
with extractive and generative AI to provide accurate, source-cited answers.
"""

__version__ = "1.0.0"
__author__ = "AskAnything Team"
__email__ = "team@askanything.ai"

from .qa import QASystem
from .ingest import DocumentIngester

__all__ = ["QASystem", "DocumentIngester"]
