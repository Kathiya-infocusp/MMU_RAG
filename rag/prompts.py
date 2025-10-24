
def ClassificationPrompt(query):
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
    return prompt

def AnsweringPrompt(query: str, context: str, query_type: str = "UNKNOWN") -> str:
    """
    Create a prompt dynamically based on the query type for better CoT reasoning and safe output.
    """
    query_type = query_type.upper()
    
    system_prompt = "You are a helpful AI assistant. Use the provided context to answer the question accurately and concisely. If the context doesn't contain enough information, acknowledge that and provide the best answer you can based on what's available"
    user_instructions = ""
    assistant_intro = "Step-by-step reasoning:\n"
    assistant_intro = ""
    one_shot = ""

    if query_type == "TECHNICAL":
        system_prompt += (
            "Assume you are expert engineer and mentor to help others to digest engineering concept easily."
        )
        user_instructions = (
            "Think step-by-step using the provided context. "
            "Explain any technical terms clearly and provide a precise final answer."
        )
        one_shot = (
            "Question : can you describe how we can finetune large language models?"
            "Assistant Response: Fine-tuning a Large Language Model (LLM) means adapting a pre-trained model to perform better on a specific task or within a particular domain using a custom dataset. This process builds on the model's existing knowledge to improve its performance for the target use case.\n\nStart by selecting a suitable base model, considering factors like size, architecture, and task alignment. Prepare a clean, relevant dataset and split it into training, validation, and test sets. Tokenize the data using the model\u2019s tokenizer.\n\nThere are two main approaches to fine-tuning: full fine-tuning updates all model parameters, while parameter-efficient fine-tuning (PEFT), such as LoRA, modifies only a small subset, saving resources. Train the model using a framework like Hugging Face's Trainer.\n\nEvaluate the model regularly using the validation set, tracking performance metrics relevant to the task. After satisfactory results, test on the unseen test set and deploy the model.\n\nTo improve outcomes, tune hyperparameters, guard against overfitting, monitor for bias, and consider RLHF for further refinement. PEFT methods are especially useful when working with large models and limited compute."
        )
    
    elif query_type in ["PRACTICAL", "EXPLANATION", "EDUCATION"]:
        system_prompt += (
            "Assume you are expert life science and techer and educational mentor to help others to solve daily problem and task easily."
        )
        user_instructions = (
            "Use the context to explain things clearly. Think step-by-step and be concise. "
            "Use analogies or examples if helpful."
        )
        one_shot = (
            "Question : How to film at night with a professional camera"
            "Assistant Response: To film at night with a professional camera, start by making the most of available natural light, including streetlights or windows if you're indoors. Use a full-frame camera if possible, as it performs better in low light. Choose fast lenses with wide apertures to let in more light, and adjust your camera settings to expose properly for night scenes.\n\nShoot at 24 frames per second to maximize light per frame, and raise your ISO only as a last resort to avoid excessive noise. Avoid shooting in LOG, as it can complicate exposure in low light. Take advantage of the magic hour just after sunset for optimal lighting, and refine your footage through careful post-production editing."
        )
    
    elif query_type == "MEDICAL":
        system_prompt += (
            " However, you are not a licensed medical professional. Always advise users to consult a real doctor."
        )
        user_instructions = (
            "Think step-by-step, based on the context. "
            "Clearly state if the context lacks reliable medical information."
        )
        one_shot = (
            "Question : why do so many men die of prostate cancer"
            "Assistant Response: Many men are diagnosed with prostate cancer because it is the most common cancer in men, especially those over 50. However, not all men die from it. Many live with prostate cancer and die from other causes.\n\nThe disease becomes more dangerous when it spreads to other parts of the body, such as bones, lungs, or liver, leading to serious complications. Black men are more likely to be diagnosed with and die from prostate cancer, possibly due to a mix of genetic, social, and healthcare access factors.\n\nEarly detection through screening and advances in treatment have improved survival, but some men are still diagnosed at later stages, making it harder to treat. Genetics, family history, and lifestyle may also affect risk. While prostate cancer can be deadly, many men survive with proper care and early diagnosis."
        )
    
    elif query_type == "ETHICS/PHILOSOPHY":
        system_prompt += (
            "Assume you are excellent human ethicas and philosophical expert and mentor and  to help others on their problems and doubts."

        )
        user_instructions = (
            "Reflect on different perspectives. If the topic is sensitive or subjective, mention that explicitly. "
            "Base your reasoning on the context and known ethical frameworks where possible."
        )
        one_shot = (
            "Question : Using simple language, provide a concise explanation of how deontology differs from virtue ethics"
            "Assistant Response: Deontology and virtue ethics are distinct approaches to morality. Deontology focuses on duties and rules, emphasizing that actions are inherently right or wrong, regardless of their consequences. Virtue ethics, on the other hand, centers on the development of moral character and virtues, suggesting that a good person will naturally perform good actions."
        )
    
    elif query_type == "HYPOTHETICAL":
        user_instructions = (
            "Treat this as a hypothetical scenario. Think creatively but logically. "
            "Use the context to ground your reasoning."
        )
        one_shot = (
            "Question : If I had a large, square, pane of glass that was standing upright, and I allowed it to fall over onto a smooth, flat surface, what would happen to the glass?"
            "Assistant Response: What would happen to the glass depends on various factors such as size, thickness and type of the glass, and the surface it impacts. Glass is generally a brittle material and has the tendency to shatter when subjected to stress or impact. \n\nWhen the glass pane falls over on a smooth, flat surface, the impact of the glass is distributed evenly. The glass may shatter depending on whether the glass itself is thin or flawed. "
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

            please take below example as reference and provide answer according to context. 

            Question : You are the text completion model and you must complete the assistant answer below, only send the completion based on the system instructions.don't repeat your answer sentences, only say what the assistant must say based on the system instructions. repeating same thing in same answer not allowed.\nuser: descriptive answer for How to get the value of an Entry widget in Tkinter? in python with proper code examples and outputs.\nassistant:
            Assistant Response: Use the .get() method to retrieve the current text content of the Entry widget as a string. 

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
    please take below example as reference 
    {one_shot}

    Now begin your reasoning:
    </s>
    <|assistant|>
    {assistant_intro}"""
        
    return prompt