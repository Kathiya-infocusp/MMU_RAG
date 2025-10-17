import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,  TextIteratorStreamer
from threading import Thread
from typing import List, Dict, Generator
import logging
import os 
# from google.colab import userdata

logger = logging.getLogger(__name__)

class AnswerGenerator:
    """Generate answers using a local language model"""
    
    def __init__(self, model_name: str, use_8bit: bool = True, use_4bit: bool = False):
        self.model_name = model_name
        self.use_8bit = use_8bit
        self.use_4bit = use_4bit
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
    def load_model(self):
        """Load model and tokenizer with quantization"""
        if self.model is not None:
            return
        
        logger.info(f"Loading generator model: {self.model_name}")
        
        # Configure quantization
        quantization_config = None
        if self.use_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
        elif self.use_8bit:
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True
            )
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        model_kwargs = {
            "device_map": "auto",
            "dtype": torch.float16, 
            # "token":userdata.get('HF_TOKEN'),

        }
        
        if quantization_config:
            model_kwargs["quantization_config"] = quantization_config
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **model_kwargs
        )
        
        logger.info(f"Model loaded on {self.device}")
    
    def create_prompt(self, query: str, context: str) -> str:
        """Create a RAG prompt"""
        prompt = f"""<|system|>
You are a helpful AI assistant. Use the provided context to answer the question accurately and concisely. If the context doesn't contain enough information, acknowledge that and provide the best answer you can based on what's available.
</s>
<|user|>
Context:
{context}

Question: {query}
</s>
<|assistant|>
"""
        return prompt
    
    def generate(self, query: str, context: str, 
                 max_new_tokens: int = 1024,
                 temperature: float = 0.7,
                 top_p: float = 0.9) -> str:
        """Generate answer given query and context"""
        self.load_model()
        
        prompt = self.create_prompt(query, context)
        
        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # Decode
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the assistant's response
        if "<|assistant|>" in full_response:
            response = full_response.split("<|assistant|>")[-1].strip()
        else:
            response = full_response[len(prompt):].strip()
        
        return response
    
    def generate_stream(self, query: str, context: str,
                       max_new_tokens: int = 1024,
                       temperature: float = 0.7,
                       top_p: float = 0.9) -> Generator[str, None, None]:
        """Generate answer with streaming"""
        self.load_model()

        # Prepare the prompt and inputs
        prompt = self.create_prompt(query, context)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Setup the streamer
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

        # Generate in a separate thread to stream tokens as they are produced
        generation_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        # Yield tokens as they become available
        for token in streamer:
            yield token
