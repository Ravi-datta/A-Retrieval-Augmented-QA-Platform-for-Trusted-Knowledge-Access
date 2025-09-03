"""Unit tests for evaluation metrics."""

import pytest
from askanything.eval.metrics import (
    normalize_text,
    calculate_em,
    calculate_f1,
    calculate_bleu,
    calculate_similarity,
    calculate_metrics,
    evaluate_batch
)


class TestMetrics:
    """Test cases for evaluation metrics."""
    
    def test_normalize_text(self):
        """Test text normalization."""
        # Test basic normalization
        text = "Hello, World!  This   is a test."
        normalized = normalize_text(text)
        assert normalized == "hello world this is a test"
        
        # Test empty text
        assert normalize_text("") == ""
        assert normalize_text("   ") == ""
    
    def test_calculate_em_exact_match(self):
        """Test exact match calculation for identical texts."""
        prediction = "The answer is 42."
        ground_truth = "The answer is 42."
        
        em_score = calculate_em(prediction, ground_truth)
        assert em_score == 1.0
    
    def test_calculate_em_different_case(self):
        """Test exact match calculation with different case."""
        prediction = "The Answer Is 42."
        ground_truth = "the answer is 42"
        
        em_score = calculate_em(prediction, ground_truth)
        assert em_score == 1.0
    
    def test_calculate_em_different_punctuation(self):
        """Test exact match calculation with different punctuation."""
        prediction = "The answer is 42!"
        ground_truth = "The answer is 42"
        
        em_score = calculate_em(prediction, ground_truth)
        assert em_score == 1.0
    
    def test_calculate_em_no_match(self):
        """Test exact match calculation for different texts."""
        prediction = "The answer is 42."
        ground_truth = "The answer is 43."
        
        em_score = calculate_em(prediction, ground_truth)
        assert em_score == 0.0
    
    def test_calculate_f1_perfect_match(self):
        """Test F1 calculation for perfect match."""
        prediction = "The answer is 42"
        ground_truth = "The answer is 42"
        
        f1_score = calculate_f1(prediction, ground_truth)
        assert f1_score == 1.0
    
    def test_calculate_f1_partial_match(self):
        """Test F1 calculation for partial match."""
        prediction = "The answer is 42"
        ground_truth = "The answer is 42 and correct"
        
        f1_score = calculate_f1(prediction, ground_truth)
        assert 0.0 < f1_score < 1.0
    
    def test_calculate_f1_no_match(self):
        """Test F1 calculation for no match."""
        prediction = "The answer is 42"
        ground_truth = "The answer is 43"
        
        f1_score = calculate_f1(prediction, ground_truth)
        assert f1_score == 0.0
    
    def test_calculate_f1_empty_texts(self):
        """Test F1 calculation with empty texts."""
        # Both empty
        f1_score = calculate_f1("", "")
        assert f1_score == 0.0
        
        # One empty
        f1_score = calculate_f1("", "some text")
        assert f1_score == 0.0
        
        f1_score = calculate_f1("some text", "")
        assert f1_score == 0.0
    
    def test_calculate_bleu_perfect_match(self):
        """Test BLEU calculation for perfect match."""
        prediction = "The answer is 42"
        ground_truth = "The answer is 42"
        
        bleu_score = calculate_bleu(prediction, ground_truth)
        assert bleu_score == 1.0
    
    def test_calculate_bleu_partial_match(self):
        """Test BLEU calculation for partial match."""
        prediction = "The answer is 42"
        ground_truth = "The answer is 42 and correct"
        
        bleu_score = calculate_bleu(prediction, ground_truth)
        assert 0.0 < bleu_score < 1.0
    
    def test_calculate_similarity(self):
        """Test similarity calculation."""
        prediction = "The answer is 42"
        ground_truth = "The answer is 42"
        
        similarity = calculate_similarity(prediction, ground_truth)
        assert similarity == 1.0
        
        # Test different texts
        prediction = "The answer is 42"
        ground_truth = "The answer is 43"
        
        similarity = calculate_similarity(prediction, ground_truth)
        assert 0.0 < similarity < 1.0
    
    def test_calculate_metrics(self):
        """Test calculation of all metrics."""
        prediction = "The answer is 42"
        ground_truth = "The answer is 42"
        
        metrics = calculate_metrics(prediction, ground_truth)
        
        assert 'em' in metrics
        assert 'f1' in metrics
        assert 'bleu' in metrics
        assert 'similarity' in metrics
        
        assert metrics['em'] == 1.0
        assert metrics['f1'] == 1.0
        assert metrics['bleu'] == 1.0
        assert metrics['similarity'] == 1.0
    
    def test_evaluate_batch(self):
        """Test batch evaluation."""
        predictions = [
            "The answer is 42",
            "The answer is 43",
            "The answer is 42"
        ]
        ground_truths = [
            "The answer is 42",
            "The answer is 42",
            "The answer is 42"
        ]
        
        batch_metrics = evaluate_batch(predictions, ground_truths)
        
        assert 'em' in batch_metrics
        assert 'f1' in batch_metrics
        assert 'bleu' in batch_metrics
        assert 'similarity' in batch_metrics
        
        # First and third should be perfect matches, second should be partial
        assert batch_metrics['em'] == pytest.approx(2/3, rel=1e-2)
        assert 0.0 < batch_metrics['f1'] < 1.0
    
    def test_evaluate_batch_mismatched_lengths(self):
        """Test batch evaluation with mismatched lengths."""
        predictions = ["The answer is 42"]
        ground_truths = ["The answer is 42", "The answer is 43"]
        
        with pytest.raises(ValueError, match="Number of predictions must match"):
            evaluate_batch(predictions, ground_truths)
