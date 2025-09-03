"""Evaluation metrics for question answering."""

import re
from typing import List, Dict, Any, Tuple
import logging
from difflib import SequenceMatcher

logger = logging.getLogger(__name__)


def normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    # Convert to lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove punctuation (keep alphanumeric and spaces)
    text = re.sub(r'[^\w\s]', '', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def calculate_em(prediction: str, ground_truth: str) -> float:
    """
    Calculate Exact Match (EM) score.
    
    Args:
        prediction: Predicted answer
        ground_truth: Ground truth answer
        
    Returns:
        EM score (1.0 if exact match, 0.0 otherwise)
    """
    pred_normalized = normalize_text(prediction)
    gt_normalized = normalize_text(ground_truth)
    
    return 1.0 if pred_normalized == gt_normalized else 0.0


def calculate_f1(prediction: str, ground_truth: str) -> float:
    """
    Calculate F1 score based on word overlap.
    
    Args:
        prediction: Predicted answer
        ground_truth: Ground truth answer
        
    Returns:
        F1 score between 0.0 and 1.0
    """
    pred_normalized = normalize_text(prediction)
    gt_normalized = normalize_text(ground_truth)
    
    pred_tokens = pred_normalized.split()
    gt_tokens = gt_normalized.split()
    
    if not pred_tokens or not gt_tokens:
        return 0.0
    
    # Calculate common tokens
    common = set(pred_tokens) & set(gt_tokens)
    
    if not common:
        return 0.0
    
    # Calculate precision and recall
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gt_tokens)
    
    # Calculate F1
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * (precision * recall) / (precision + recall)
    return f1


def calculate_bleu(prediction: str, ground_truth: str, n_grams: int = 4) -> float:
    """
    Calculate BLEU score for text similarity.
    
    Args:
        prediction: Predicted answer
        ground_truth: Ground truth answer
        n_grams: Maximum n-gram size to consider
        
    Returns:
        BLEU score between 0.0 and 1.0
    """
    pred_normalized = normalize_text(prediction)
    gt_normalized = normalize_text(ground_truth)
    
    pred_tokens = pred_normalized.split()
    gt_tokens = gt_normalized.split()
    
    if not pred_tokens or not gt_tokens:
        return 0.0
    
    # Calculate n-gram precision for each n
    precisions = []
    
    for n in range(1, n_grams + 1):
        if len(pred_tokens) < n:
            precisions.append(0.0)
            continue
        
        # Generate n-grams
        pred_ngrams = [tuple(pred_tokens[i:i+n]) for i in range(len(pred_tokens) - n + 1)]
        gt_ngrams = [tuple(gt_tokens[i:i+n]) for i in range(len(gt_tokens) - n + 1)]
        
        if not pred_ngrams:
            precisions.append(0.0)
            continue
        
        # Count matches
        matches = 0
        for pred_ngram in pred_ngrams:
            if pred_ngram in gt_ngrams:
                matches += 1
        
        precision = matches / len(pred_ngrams)
        precisions.append(precision)
    
    # Calculate geometric mean of precisions
    if not precisions or all(p == 0.0 for p in precisions):
        return 0.0
    
    # Use arithmetic mean for simplicity
    avg_precision = sum(precisions) / len(precisions)
    
    # Apply brevity penalty
    if len(pred_tokens) < len(gt_tokens):
        bp = len(pred_tokens) / len(gt_tokens)
    else:
        bp = 1.0
    
    bleu = bp * avg_precision
    return bleu


def calculate_similarity(prediction: str, ground_truth: str) -> float:
    """
    Calculate text similarity using sequence matching.
    
    Args:
        prediction: Predicted answer
        ground_truth: Ground truth answer
        
    Returns:
        Similarity score between 0.0 and 1.0
    """
    pred_normalized = normalize_text(prediction)
    gt_normalized = normalize_text(ground_truth)
    
    if not pred_normalized or not gt_normalized:
        return 0.0
    
    # Use SequenceMatcher for similarity
    matcher = SequenceMatcher(None, pred_normalized, gt_normalized)
    return matcher.ratio()


def calculate_metrics(prediction: str, ground_truth: str) -> Dict[str, float]:
    """
    Calculate all evaluation metrics for a prediction.
    
    Args:
        prediction: Predicted answer
        ground_truth: Ground truth answer
        
    Returns:
        Dictionary containing all metrics
    """
    return {
        'em': calculate_em(prediction, ground_truth),
        'f1': calculate_f1(prediction, ground_truth),
        'bleu': calculate_bleu(prediction, ground_truth),
        'similarity': calculate_similarity(prediction, ground_truth)
    }


def evaluate_batch(
    predictions: List[str],
    ground_truths: List[str]
) -> Dict[str, float]:
    """
    Evaluate a batch of predictions.
    
    Args:
        predictions: List of predicted answers
        ground_truths: List of ground truth answers
        
    Returns:
        Dictionary containing average metrics
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("Number of predictions must match number of ground truths")
    
    all_metrics = []
    
    for pred, gt in zip(predictions, ground_truths):
        metrics = calculate_metrics(pred, gt)
        all_metrics.append(metrics)
    
    # Calculate averages
    avg_metrics = {}
    for metric_name in all_metrics[0].keys():
        avg_metrics[metric_name] = sum(m[metric_name] for m in all_metrics) / len(all_metrics)
    
    return avg_metrics


def evaluate_with_multiple_ground_truths(
    prediction: str,
    ground_truths: List[str]
) -> Dict[str, float]:
    """
    Evaluate prediction against multiple possible ground truths.
    
    Args:
        prediction: Predicted answer
        ground_truths: List of possible ground truth answers
        
    Returns:
        Dictionary containing best metrics
    """
    best_metrics = None
    best_score = -1.0
    
    for gt in ground_truths:
        metrics = calculate_metrics(prediction, gt)
        # Use F1 as the primary metric for selection
        if metrics['f1'] > best_score:
            best_score = metrics['f1']
            best_metrics = metrics
    
    return best_metrics or {'em': 0.0, 'f1': 0.0, 'bleu': 0.0, 'similarity': 0.0}
