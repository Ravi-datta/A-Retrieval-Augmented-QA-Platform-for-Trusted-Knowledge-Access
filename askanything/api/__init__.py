"""FastAPI server for the AskAnything QA system."""

from .main import app, create_qa_system

__all__ = ["app", "create_qa_system"]
