import json
from pathlib import Path
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

class DocumentLoader:
    """Load documents from various sources"""
    
    def __init__(self, docs_dir: Path):
        self.docs_dir = docs_dir
        
    def load_json(self, filepath: Path) -> List[Dict]:
        """Load documents from JSON file"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Handle both list of docs and single doc
            if isinstance(data, list):
                return data
            elif isinstance(data, dict):
                return [data]
            else:
                logger.warning(f"Unexpected data format in {filepath}")
                return []
        except Exception as e:
            logger.error(f"Error loading {filepath}: {e}")
            return []
    
    def load_all(self) -> List[Dict]:
        """Load all documents from docs directory"""
        documents = []
        
        # Load JSON files
        for json_file in self.docs_dir.glob("*.json"):
            docs = self.load_json(json_file)
            documents.extend(docs)
            logger.info(f"Loaded {len(docs)} documents from {json_file.name}")
        
        # Load text files
        for txt_file in self.docs_dir.glob("*.txt"):
            try:
                with open(txt_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                documents.append({
                    "id": txt_file.stem,
                    "title": txt_file.stem,
                    "text": content
                })
                logger.info(f"Loaded document from {txt_file.name}")
            except Exception as e:
                logger.error(f"Error loading {txt_file}: {e}")
        
        logger.info(f"Total documents loaded: {len(documents)}")
        return documents
    
    def load_from_dict(self, doc_dict: Dict) -> Dict:
        """Load a single document from dictionary"""
        required_fields = ["text"]
        if not all(field in doc_dict for field in required_fields):
            raise ValueError(f"Document must contain fields: {required_fields}")
        
        # Ensure document has an ID
        if "id" not in doc_dict:
            doc_dict["id"] = f"doc_{hash(doc_dict['text'])}"
        
        return doc_dict
