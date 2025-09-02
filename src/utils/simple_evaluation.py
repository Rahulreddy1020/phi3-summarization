"""
Simple evaluation utilities for summarization models.
"""

from rouge_score import rouge_scorer
from typing import List, Dict
import numpy as np


def compute_rouge_scores(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """Compute ROUGE scores for predictions vs references."""
    
    rouge_scorer_obj = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'], 
        use_stemmer=True
    )
    
    scores = {
        'rouge1': [],
        'rouge2': [],
        'rougeL': [],
    }
    
    for pred, ref in zip(predictions, references):
        rouge_scores = rouge_scorer_obj.score(ref, pred)
        
        scores['rouge1'].append(rouge_scores['rouge1'].fmeasure)
        scores['rouge2'].append(rouge_scores['rouge2'].fmeasure)
        scores['rougeL'].append(rouge_scores['rougeL'].fmeasure)
    
    # Average scores
    avg_scores = {}
    for metric, values in scores.items():
        avg_scores[metric] = np.mean(values)
        avg_scores[f"{metric}_std"] = np.std(values)
    
    return avg_scores