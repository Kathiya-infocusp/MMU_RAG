import re
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)

class TextCleaner:
    """Clean and normalize text data"""
    
    def __init__(self):
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self.whitespace_pattern = re.compile(r'\s+')
    
    def clean_text(self, text: str, 
                   remove_urls: bool = False,
                   remove_emails: bool = False,
                   normalize_whitespace: bool = True,
                   lowercase: bool = False) -> str:
        """Clean a single text string"""
        if not text:
            return ""
        
        cleaned = text
        
        # Remove URLs if requested
        if remove_urls:
            cleaned = self.url_pattern.sub(' ', cleaned)
        
        # Remove emails if requested
        if remove_emails:
            cleaned = self.email_pattern.sub(' ', cleaned)
        
        # Normalize whitespace
        if normalize_whitespace:
            cleaned = self.whitespace_pattern.sub(' ', cleaned)
            cleaned = cleaned.strip()
        
        # Lowercase
        if lowercase:
            cleaned = cleaned.lower()
        
        return cleaned
    
    def clean_document(self, document: Dict) -> Dict:
        """Clean a document dictionary"""
        cleaned_doc = document.copy()
        
        # Clean text field
        if "text" in cleaned_doc:
            cleaned_doc["text"] = self.clean_text(
                cleaned_doc["text"],
                normalize_whitespace=True
            )
        
        # Clean title field if present
        if "title" in cleaned_doc:
            cleaned_doc["title"] = self.clean_text(
                cleaned_doc["title"],
                normalize_whitespace=True
            )
        
        return cleaned_doc
    
    def clean_documents(self, documents: List[Dict]) -> List[Dict]:
        """Clean a list of documents"""
        cleaned_docs = []
        for doc in documents:
            try:
                cleaned = self.clean_document(doc)
                if cleaned.get("text"):  # Only keep docs with non-empty text
                    cleaned_docs.append(cleaned)
            except Exception as e:
                logger.error(f"Error cleaning document {doc.get('id', 'unknown')}: {e}")
        
        logger.info(f"Cleaned {len(cleaned_docs)}/{len(documents)} documents")
        return cleaned_docs
