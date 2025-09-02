#!/usr/bin/env python3
"""
Fine-tune Phi-3 8B model on CaseSumm dataset for legal summarization.
"""

import os
import yaml
import torch
import wandb
import argparse
from pathlib import Path
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
from datasets import Dataset

import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from model.phi3_model import Phi3SummarizationModel
from data.dataset_processor import CaseSummDataProcessor


def load_config(config_path: str) -> dict:
    """Load training configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def setup_training_args(config: dict) -> TrainingArguments:
    """Setup training arguments from config."""
    train_config = config["training"]
    
    return TrainingArguments(
        output_dir=train_config["output_dir"],
        num_train_epochs=train_config["num_train_epochs"],
        per_device_train_batch_size=train_config["per_device_train_batch_size"],
        per_device_eval_batch_size=train_config["per_device_eval_batch_size"],
        gradient_accumulation_steps=train_config["gradient_accumulation_steps"],
        learning_rate=train_config["learning_rate"],
        weight_decay=train_config["weight_decay"],
        warmup_ratio=train_config["warmup_ratio"],
        lr_scheduler_type=train_config["lr_scheduler_type"],
        logging_steps=train_config["logging_steps"],
        eval_steps=train_config["eval_steps"],
        save_steps=train_config["save_steps"],
        evaluation_strategy=train_config["evaluation_strategy"],
        save_strategy=train_config["save_strategy"],
        load_best_model_at_end=train_config["load_best_model_at_end"],
        metric_for_best_model=train_config["metric_for_best_model"],
        greater_is_better=train_config["greater_is_better"],
        save_total_limit=train_config["save_total_limit"],
        dataloader_pin_memory=train_config["dataloader_pin_memory"],
        gradient_checkpointing=train_config["gradient_checkpointing"],
        fp16=train_config["fp16"],
        optim=train_config["optim"],
        group_by_length=train_config["group_by_length"],
        report_to=train_config["report_to"],
        run_name=f"phi3-casesum-{train_config['learning_rate']}",
    )


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Phi-3 8B on CaseSumm")
    parser.add_argument("--config", default="configs/phi3_config.yaml", help="Config file path")
    parser.add_argument("--wandb-project", default="phi3-summarization", help="W&B project name")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Initialize W&B
    wandb.init(
        project=args.wandb_project,
        config=config,
        name=f"phi3-casesum-{config['training']['learning_rate']}"
    )
    
    print("Setting up model...")
    
    # Initialize model
    phi3_model = Phi3SummarizationModel(config["model"]["name"])
    phi3_model.load_model(
        use_4bit=config["model"]["use_4bit_quantization"],
        device_map=config["model"]["device_map"]
    )
    
    # Setup LoRA
    phi3_model.setup_lora(
        r=config["lora"]["r"],
        lora_alpha=config["lora"]["lora_alpha"],
        lora_dropout=config["lora"]["lora_dropout"],
        target_modules=config["lora"]["target_modules"]
    )
    
    print("Processing dataset...")
    
    # Load and process data
    data_processor = CaseSummDataProcessor(config["data"]["data_dir"])
    samples = data_processor.load_high_quality_samples(
        config["data"]["high_quality_samples_file"]
    )
    
    # Filter by context length
    samples = data_processor.filter_by_context_length(
        samples, 
        phi3_model.tokenizer,
        config["model"]["max_context_length"]
    )
    
    # Create train/val split
    train_samples, val_samples = data_processor.create_train_val_split(
        samples,
        val_ratio=config["data"]["val_ratio"],
        seed=config["data"]["seed"]
    )
    
    # Convert to HuggingFace datasets
    train_dataset = Dataset.from_list(train_samples)
    val_dataset = Dataset.from_list(val_samples)
    
    # Tokenize datasets
    train_dataset = train_dataset.map(
        lambda x: phi3_model.tokenize_data(x),
        batched=True,
        remove_columns=train_dataset.column_names
    )
    
    val_dataset = val_dataset.map(
        lambda x: phi3_model.tokenize_data(x),
        batched=True,
        remove_columns=val_dataset.column_names
    )
    
    print("Setting up training...")
    
    # Setup training arguments
    training_args = setup_training_args(config)
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=phi3_model.tokenizer,
        mlm=False,
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=phi3_model.peft_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=phi3_model.tokenizer,
    )
    
    print("Starting training...")
    
    # Train the model
    trainer.train()
    
    # Save the final model
    trainer.save_model()
    phi3_model.tokenizer.save_pretrained(training_args.output_dir)
    
    print(f"Training completed! Model saved to {training_args.output_dir}")
    
    # Log final stats
    stats = data_processor.get_sample_stats(samples)
    wandb.log({"final_stats": stats})
    
    wandb.finish()


if __name__ == "__main__":
    main()