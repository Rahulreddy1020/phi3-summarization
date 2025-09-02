"""
Evaluation utilities for summarization models.
"""

import torch
from rouge_score import rouge_scorer
from typing import List, Dict
import numpy as np


class SummarizationEvaluator:
    """Evaluate summarization model performance."""
    
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'], 
            use_stemmer=True
        )
    
    def compute_rouge_scores(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Compute ROUGE scores for predictions vs references."""
        scores = {
            'rouge1_f': [],
            'rouge1_p': [],
            'rouge1_r': [],
            'rouge2_f': [],
            'rouge2_p': [],
            'rouge2_r': [],
            'rougeL_f': [],
            'rougeL_p': [],
            'rougeL_r': [],
        }
        
        for pred, ref in zip(predictions, references):
            rouge_scores = self.rouge_scorer.score(ref, pred)
            
            scores['rouge1_f'].append(rouge_scores['rouge1'].fmeasure)
            scores['rouge1_p'].append(rouge_scores['rouge1'].precision)
            scores['rouge1_r'].append(rouge_scores['rouge1'].recall)
            
            scores['rouge2_f'].append(rouge_scores['rouge2'].fmeasure)
            scores['rouge2_p'].append(rouge_scores['rouge2'].precision)
            scores['rouge2_r'].append(rouge_scores['rouge2'].recall)
            
            scores['rougeL_f'].append(rouge_scores['rougeL'].fmeasure)
            scores['rougeL_p'].append(rouge_scores['rougeL'].precision)
            scores['rougeL_r'].append(rouge_scores['rougeL'].recall)
        
        # Average scores
        avg_scores = {}
        for metric, values in scores.items():
            avg_scores[metric] = np.mean(values)
            avg_scores[f"{metric}_std"] = np.std(values)
        
        return avg_scores
    
    def evaluate_model(self, model, val_dataset, max_samples: int = 100) -> Dict[str, float]:
        """Evaluate model on validation dataset."""
        model.eval()
        
        predictions = []
        references = []
        
        # Sample subset for evaluation
        eval_samples = val_dataset.select(range(min(len(val_dataset), max_samples)))
        
        print(f"Evaluating on {len(eval_samples)} samples...")
        
        for i, sample in enumerate(eval_samples):
            if i % 10 == 0:
                print(f"Evaluating sample {i+1}/{len(eval_samples)}")
                
            # Generate summary
            summary = model.generate_summary(
                sample["input_text"],
                max_new_tokens=512
            )
            
            predictions.append(summary)
            references.append(sample["target_summary"])
        
        # Compute ROUGE scores
        rouge_scores = self.compute_rouge_scores(predictions, references)
        
        return rouge_scores