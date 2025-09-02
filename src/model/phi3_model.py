"""
Phi-3 8B model setup and configuration for summarization fine-tuning.
"""

import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
import logging

logger = logging.getLogger(__name__)


class Phi3SummarizationModel:
    """Wrapper for Phi-3 8B model with LoRA fine-tuning setup."""
    
    def __init__(self, model_name: str = "microsoft/Phi-3-mini-4k-instruct"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.peft_model = None
        
    def load_model(self, use_4bit: bool = True, device_map: str = "auto"):
        """Load Phi-3 model with optional 4-bit quantization."""
        print(f"Loading {self.model_name}...")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            padding_side="left"
        )
        
        # Add pad token if missing
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # Configure quantization
        quantization_config = None
        if use_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=quantization_config,
            device_map=device_map,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager"
        )
        
        # Enable gradient checkpointing
        self.model.gradient_checkpointing_enable()
        
        logger.info(f"Model loaded successfully on {device_map}")
        
    def setup_lora(self, 
                   r: int = 16, 
                   lora_alpha: int = 32, 
                   lora_dropout: float = 0.1,
                   target_modules: list = None):
        """Setup LoRA for parameter-efficient fine-tuning."""
        
        if target_modules is None:
            # Target attention and MLP layers for Phi-3
            target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ]
        
        lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        
        self.peft_model = get_peft_model(self.model, lora_config)
        self.peft_model.print_trainable_parameters()
        
        logger.info("LoRA configuration applied successfully")
        
    def format_prompt(self, text: str, summary: str = None) -> str:
        """Format input text for summarization task."""
        if summary is None:
            # Inference mode
            return f"""<|system|>
You are a legal document summarization expert. Create a concise, accurate summary of the following legal text.
<|user|>
Summarize the following legal document:

{text}
<|assistant|>
"""
        else:
            # Training mode
            return f"""<|system|>
You are a legal document summarization expert. Create a concise, accurate summary of the following legal text.
<|user|>
Summarize the following legal document:

{text}
<|assistant|>
{summary}<|end|>"""
    
    def tokenize_data(self, examples, max_length: int = 4096):
        """Tokenize examples for training."""
        model_inputs = {"input_ids": [], "attention_mask": [], "labels": []}
        
        for text, summary in zip(examples["input_text"], examples["target_summary"]):
            # Format the complete prompt
            formatted_prompt = self.format_prompt(text, summary)
            
            # Tokenize
            encoded = self.tokenizer(
                formatted_prompt,
                max_length=max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt"
            )
            
            # For causal LM, labels are the same as input_ids
            model_inputs["input_ids"].append(encoded["input_ids"].squeeze())
            model_inputs["attention_mask"].append(encoded["attention_mask"].squeeze())
            model_inputs["labels"].append(encoded["input_ids"].squeeze().clone())
        
        return model_inputs
    
    def generate_summary(self, text: str, max_new_tokens: int = 512) -> str:
        """Generate summary for given text."""
        if self.peft_model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
            
        prompt = self.format_prompt(text)
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=3584,  # Leave room for generation
            truncation=True
        ).to(self.peft_model.device)
        
        with torch.no_grad():
            outputs = self.peft_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode only the generated part
        generated_text = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:], 
            skip_special_tokens=True
        )
        
        return generated_text.strip()