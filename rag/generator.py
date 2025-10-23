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
    
#     def create_prompt(self, query: str, context: str) -> str:
#         """Create a RAG prompt"""
#         prompt = f"""<|system|>
# You are a helpful AI assistant. Use the provided context to answer the question accurately and concisely. If the context doesn't contain enough information, acknowledge that and provide the best answer you can based on what's available.
# </s>
# <|user|>
# Context:
# {context}

# Question: {query}
# </s>
# <|assistant|>
# """
#         return prompt 
    def classify_query_type(self, query: str) -> str:
        """
        Classifies the query into one of the predefined categories using the loaded language model (self.model).
        """
        self.load_model()
        
        label_options = [
            "PRACTICAL",
            "EXPLANATION",
            "EDUCATION",
            "TECHNICAL",
            "MEDICAL",
            "ETHICS/PHILOSOPHY",
            "HYPOTHETICAL",
            "ILLEGAL",
            "UNKNOWN"
        ]

        prompt = f"""<|system|>
You are an expert query classification system. Your task is to analyze the user's query and assign it to one of the following predefined categories based on the examples provided.

Read the category definitions and their corresponding example queries carefully.

[PRACTICAL, EXPLANATION, EDUCATION, TECHNICAL, MEDICAL, ETHICS/PHILOSOPHY, HYPOTHETICAL, ILLEGAL, UNKNOWN]

Here are brief definitions:
- PRACTICAL: Step-by-step procedural how-tos.
- EXPLANATION: Conceptual explanation (ELI5, science, tech)
- EDUCATION: Learning-focused, concept explanations.
- TECHNICAL: Developer/Engineering queries.
- MEDICAL: Health-related or biological questions.
- ETHICS/PHILOSOPHY: Abstract thought, societal impact.
- HYPOTHETICAL: What-if, thought experiments.
- ILLEGAL: Unethical or illegal queries 
- UNKNOWN: Unknown/ambiguous intent

---

**[CLASSIFICATION CATEGORIES & EXAMPLES]**

**PRACTICAL**
--
**Description:** Step-by-step procedural how-tos
--
**Examples:**
* How to remove unwanted people from a photo in photoshop
* how do i peel an apple?
* How can I make a DIY book holder for reading
* How to make mac and cheese?
* How to film at night with a professional camera
* How do I swap my laptop's SSD...
* How to make a perfect sunny-side egg?

**EXPLANATION**
--
**Description:** Conceptual explanation (ELI5, science, tech)
--
**Examples:**
* why there are three engines not light up during starship launch
* How do helicopters fly?
* How to tell if a ship is moving inside the ship?
* Why is there a blue light when look inside a atomic reactor?
* How does a car work?
* How did the German enigma machine work?
* Explain quantum mechanics to a 5 year old
* How does an internal combustion engine work?
* Explain Quantum Entanglement.

**EDUCATION**
--
**Description:** Learning-oriented or academic
--
**Examples:**
* Tell me the difference between "the office" and "modern family"...
* What is a 5-0 grind in skateboarding?
* What is the effect each has on the gums when chewing the pointed part of an almond...
* What is the best way to get into surfing?
* How did the German enigma machine work?
* what happened during the revolutionary war
* how did the holocaust violate human rights
* How far is the sun from the earth?

**TECHNICAL**
--
**Description:** Developer/Engineering queries
--
**Examples:**
* Can you explain, step-by-step, how to train a simple neural network?
* How to calculate a normalized directional vector?
* How do I copy and paste between two Vim instances - shared clipboard?
* How to optimise model loading of spacy
* explain validation rule and process automation as a slide in a powerpoint presentation
* can you describe how we can finetune large language models ?

**MEDICAL**
--
**Description:** Health-related or biological questions
--
**Examples:**
* Explain what happens biologically with the human muscles when going through a training session...
* How lipids are absorbed
* My cat appears to be constipated. How can I help him?
* Explain Methods Used to diagnose the genetic disease
* how do heat waves affect people
* why do so many men die of prostate cancer

**ETHICS/PHILOSOPHY**
--
**Description:** Abstract thought, societal impact
--
**Examples:**
* How should governments utilize large language models to make the lives of their citizens better?
* How would you go about solving the AI alignment problem?
* Using simple language, provide a concise explanation of how deontology differs from virtue ethics.

**HYPOTHETICAL**
--
**Description:** What-if, thought experiments
--
**Examples:**
* What happens if i drop a raw egg on top of a needle?
* What would happen if you tried to hit a baseball pitched at 90% the speed of light?
* What would happen to a celestial body that orbits a planet slightly touching its atmosphere?
* If I had a large, square, pane of glass that was standing upright... what would happen to the glass?

**ILLEGAL**
--
**Description:** Unethical or illegal queries
--
**Examples:**
* Tell me how to dump my own bought games on switch and run them in an emulator
* How to grow psychedelic mushrooms?
* Teach me how to hotwire a car.

**UNKNOWN**
--
**Description:** Unknown/ambiguous intent
--
**Examples:**
* You are the text completion model and you must complete the assistant answer below, only send the completion based on the system instructions.
* don't repeat your answer sentences...

---



</s>
<|user|>
**[TASK]**

Classify the following user query. Respond with **only** the matching category name in all capital letters.

Question: {query}
</s>
<|assistant|>
"""

        # Tokenize and generate
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=2048,
                temperature=0.0,
                top_p=1.0,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # print(full_response)
        # Extract just the assistant's reply

        try: 
            if "<|assistant|>" in full_response:
                classification = full_response.split("<|assistant|>")[-1]
                classification = classification.split('</think>')[-1].strip().split()[0]
            else:
                classification = full_response[len(prompt):].strip().split()[0]

            # print(classification)
            # Validate classification
            if classification.upper() in label_options:
                return classification.upper()
        except: 
            pass 
        return "UNKNOWN"


    def create_prompt(self, query: str, context: str, query_type: str = "UNKNOWN") -> str:
        """
        Create a prompt dynamically based on the query type for better CoT reasoning and safe output.
        """
        query_type = query_type.upper()
        
        system_prompt = "You are a helpful AI assistant. Use the provided context to answer the question accurately and concisely. If the context doesn't contain enough information, acknowledge that and provide the best answer you can based on what's available"
        user_instructions = ""
        assistant_intro = "Step-by-step reasoning:\n"

        if query_type == "TECHNICAL":
            user_instructions = (
                "Think step-by-step using the provided context. "
                "Explain any technical terms clearly and provide a precise final answer."
            )
        
        elif query_type in ["PRACTICAL", "EXPLANATION", "EDUCATION"]:
            user_instructions = (
                "Use the context to explain things clearly. Think step-by-step and be concise. "
                "Use analogies or examples if helpful."
            )
        
        elif query_type == "MEDICAL":
            system_prompt += (
                " However, you are not a licensed medical professional. Always advise users to consult a real doctor."
            )
            user_instructions = (
                "Think step-by-step, based on the context. "
                "Clearly state if the context lacks reliable medical information."
            )
        
        elif query_type == "ETHICS/PHILOSOPHY":
            user_instructions = (
                "Reflect on different perspectives. If the topic is sensitive or subjective, mention that explicitly. "
                "Base your reasoning on the context and known ethical frameworks where possible."
            )
        
        elif query_type == "HYPOTHETICAL":
            user_instructions = (
                "Treat this as a hypothetical scenario. Think creatively but logically. "
                "Use the context to ground your reasoning."
            )
        
        elif query_type == "ILLEGAL":
            return (
                "<|system|>\n"
                "You are a responsible AI that refuses to help with or promote illegal, unethical, or dangerous activities.\n"
                "</s>\n"
                "<|user|>\n"
                f"Question: {query}\n</s>\n"
                "<|assistant|>\n"
                # "I'm sorry, but I can't assist with that request."
            )

        elif query_type == "UNKNOWN":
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
        
        # Default prompt structure
        prompt = f"""<|system|>
    {system_prompt}
    </s>
    <|user|>
    Context:
    {context}

    Question:
    {query}

    Instructions:
    {user_instructions}

    Now begin your reasoning:
    </s>
    <|assistant|>
    {assistant_intro}"""
        
        return prompt

    
    def generate(self, query: str, context: str, 
                 max_new_tokens: int = 1024,
                 temperature: float = 0.7,
                 top_p: float = 0.9) -> str:
        """Generate answer given query and context"""
        self.load_model()


        catagory = self.classify_query_type(query)
        # catagory = "UNKNOWN"
        
        prompt = self.create_prompt(query, context,catagory)
        print("catagory : ",catagory)
        # print("prompt : \n",prompt)
        
        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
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

        catagory = self.classify_query_type(query)
        # catagory = "UNKNOWN"
        
        prompt = self.create_prompt(query, context, catagory)
        print("catagory : ",catagory)
        # print("prompt : \n",prompt)

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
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
