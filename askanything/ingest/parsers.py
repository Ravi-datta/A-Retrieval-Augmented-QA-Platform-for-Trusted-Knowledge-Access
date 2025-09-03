"""Document parsers for different file formats."""

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional
import logging

import PyPDF2
from bs4 import BeautifulSoup
import markdown

logger = logging.getLogger(__name__)


class BaseParser(ABC):
    """Base class for document parsers."""
    
    @abstractmethod
    def parse(self, file_path: str) -> Dict[str, Any]:
        """Parse a document and return structured content."""
        pass
    
    @abstractmethod
    def can_parse(self, file_path: str) -> bool:
        """Check if this parser can handle the given file."""
        pass


class PDFParser(BaseParser):
    """Parser for PDF documents."""
    
    def can_parse(self, file_path: str) -> bool:
        """Check if file is a PDF."""
        return file_path.lower().endswith('.pdf')
    
    def parse(self, file_path: str) -> Dict[str, Any]:
        """Extract text from PDF file."""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                text_content = []
                metadata = {
                    'num_pages': len(pdf_reader.pages),
                    'title': '',
                    'author': '',
                    'subject': ''
                }
                
                # Extract text from each page
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text.strip():
                        text_content.append(f"Page {page_num + 1}:\n{page_text}")
                
                # Extract metadata if available
                if pdf_reader.metadata:
                    metadata.update({
                        'title': pdf_reader.metadata.get('/Title', ''),
                        'author': pdf_reader.metadata.get('/Author', ''),
                        'subject': pdf_reader.metadata.get('/Subject', '')
                    })
                
                return {
                    'content': '\n\n'.join(text_content),
                    'metadata': metadata,
                    'source': file_path
                }
                
        except Exception as e:
            logger.error(f"Error parsing PDF {file_path}: {e}")
            raise


class MarkdownParser(BaseParser):
    """Parser for Markdown documents."""
    
    def can_parse(self, file_path: str) -> bool:
        """Check if file is Markdown."""
        return file_path.lower().endswith(('.md', '.markdown'))
    
    def parse(self, file_path: str) -> Dict[str, Any]:
        """Parse Markdown file and extract text content."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            
            # Convert markdown to HTML first, then extract text
            html = markdown.markdown(content)
            soup = BeautifulSoup(html, 'html.parser')
            text_content = soup.get_text()
            
            # Extract headers for metadata
            headers = []
            for header in soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']):
                headers.append({
                    'level': header.name,
                    'text': header.get_text().strip()
                })
            
            metadata = {
                'headers': headers,
                'title': headers[0]['text'] if headers else Path(file_path).stem,
                'num_headers': len(headers)
            }
            
            return {
                'content': text_content,
                'metadata': metadata,
                'source': file_path
            }
            
        except Exception as e:
            logger.error(f"Error parsing Markdown {file_path}: {e}")
            raise


class HTMLParser(BaseParser):
    """Parser for HTML documents."""
    
    def can_parse(self, file_path: str) -> bool:
        """Check if file is HTML."""
        return file_path.lower().endswith(('.html', '.htm'))
    
    def parse(self, file_path: str) -> Dict[str, Any]:
        """Parse HTML file and extract text content."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            
            soup = BeautifulSoup(content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            text_content = soup.get_text()
            
            # Extract metadata
            title = soup.find('title')
            title_text = title.get_text() if title else Path(file_path).stem
            
            # Extract headers
            headers = []
            for header in soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']):
                headers.append({
                    'level': header.name,
                    'text': header.get_text().strip()
                })
            
            metadata = {
                'title': title_text,
                'headers': headers,
                'num_headers': len(headers)
            }
            
            return {
                'content': text_content,
                'metadata': metadata,
                'source': file_path
            }
            
        except Exception as e:
            logger.error(f"Error parsing HTML {file_path}: {e}")
            raise


class ParserRegistry:
    """Registry for document parsers."""
    
    def __init__(self):
        self.parsers = [
            PDFParser(),
            MarkdownParser(),
            HTMLParser()
        ]
    
    def get_parser(self, file_path: str) -> Optional[BaseParser]:
        """Get appropriate parser for file."""
        for parser in self.parsers:
            if parser.can_parse(file_path):
                return parser
        return None
    
    def parse_file(self, file_path: str) -> Dict[str, Any]:
        """Parse file using appropriate parser."""
        parser = self.get_parser(file_path)
        if not parser:
            raise ValueError(f"No parser found for file: {file_path}")
        
        return parser.parse(file_path)
