"""Main evaluation module for the AskAnything system."""

import json
import time
from typing import List, Dict, Any, Optional
import logging
from pathlib import Path
from tqdm import tqdm

from ..qa.qa_system import QASystem
from .metrics import calculate_metrics, evaluate_batch, evaluate_with_multiple_ground_truths

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluates QA system performance on gold standard datasets."""
    
    def __init__(self, qa_system: QASystem):
        """
        Initialize the evaluator.
        
        Args:
            qa_system: QA system to evaluate
        """
        self.qa_system = qa_system
    
    def evaluate_dataset(
        self,
        dataset: List[Dict[str, Any]],
        output_file: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate the QA system on a dataset.
        
        Args:
            dataset: List of question-answer pairs
            output_file: Optional file to save detailed results
            
        Returns:
            Dictionary containing evaluation results
        """
        logger.info(f"Starting evaluation on {len(dataset)} questions")
        
        results = []
        total_time = 0
        
        for i, item in enumerate(tqdm(dataset, desc="Evaluating")):
            try:
                # Extract question and ground truth
                question = item['question']
                ground_truths = item.get('answers', [item.get('answer', '')])
                if isinstance(ground_truths, str):
                    ground_truths = [ground_truths]
                
                # Get prediction from QA system
                start_time = time.time()
                qa_answer = self.qa_system.ask(question)
                prediction_time = time.time() - start_time
                total_time += prediction_time
                
                if qa_answer:
                    prediction = qa_answer.answer
                    confidence = qa_answer.confidence
                    answer_type = qa_answer.answer_type
                else:
                    prediction = ""
                    confidence = 0.0
                    answer_type = "none"
                
                # Calculate metrics
                metrics = evaluate_with_multiple_ground_truths(prediction, ground_truths)
                
                # Store result
                result = {
                    'question': question,
                    'prediction': prediction,
                    'ground_truths': ground_truths,
                    'confidence': confidence,
                    'answer_type': answer_type,
                    'prediction_time': prediction_time,
                    'metrics': metrics
                }
                results.append(result)
                
            except Exception as e:
                logger.error(f"Error evaluating question {i}: {e}")
                results.append({
                    'question': item.get('question', f'question_{i}'),
                    'prediction': '',
                    'ground_truths': item.get('answers', []),
                    'confidence': 0.0,
                    'answer_type': 'error',
                    'prediction_time': 0.0,
                    'metrics': {'em': 0.0, 'f1': 0.0, 'bleu': 0.0, 'similarity': 0.0},
                    'error': str(e)
                })
        
        # Calculate overall metrics
        predictions = [r['prediction'] for r in results]
        all_ground_truths = [r['ground_truths'][0] if r['ground_truths'] else '' for r in results]
        
        overall_metrics = evaluate_batch(predictions, all_ground_truths)
        
        # Calculate additional statistics
        avg_confidence = sum(r['confidence'] for r in results) / len(results)
        avg_prediction_time = total_time / len(results)
        
        # Count answer types
        answer_type_counts = {}
        for r in results:
            answer_type = r['answer_type']
            answer_type_counts[answer_type] = answer_type_counts.get(answer_type, 0) + 1
        
        # Compile final results
        evaluation_results = {
            'overall_metrics': overall_metrics,
            'avg_confidence': avg_confidence,
            'avg_prediction_time': avg_prediction_time,
            'answer_type_distribution': answer_type_counts,
            'total_questions': len(dataset),
            'successful_predictions': len([r for r in results if r['prediction']]),
            'detailed_results': results
        }
        
        # Save detailed results if requested
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(evaluation_results, f, indent=2)
            logger.info(f"Detailed results saved to {output_file}")
        
        logger.info(f"Evaluation completed. Overall F1: {overall_metrics['f1']:.3f}, EM: {overall_metrics['em']:.3f}")
        
        return evaluation_results
    
    def evaluate_by_category(
        self,
        dataset: List[Dict[str, Any]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate performance by question category.
        
        Args:
            dataset: List of question-answer pairs with categories
            
        Returns:
            Dictionary mapping categories to metrics
        """
        # Group questions by category
        categories = {}
        for item in dataset:
            category = item.get('category', 'unknown')
            if category not in categories:
                categories[category] = []
            categories[category].append(item)
        
        # Evaluate each category
        category_results = {}
        for category, questions in categories.items():
            logger.info(f"Evaluating category: {category} ({len(questions)} questions)")
            results = self.evaluate_dataset(questions)
            category_results[category] = results['overall_metrics']
        
        return category_results
    
    def compare_models(
        self,
        datasets: Dict[str, List[Dict[str, Any]]],
        model_configs: List[Dict[str, Any]]
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compare multiple model configurations.
        
        Args:
            datasets: Dictionary mapping dataset names to datasets
            model_configs: List of model configurations to test
            
        Returns:
            Dictionary containing comparison results
        """
        comparison_results = {}
        
        for config_name, config in model_configs.items():
            logger.info(f"Testing configuration: {config_name}")
            
            # Create new QA system with this configuration
            # This is a simplified version - in practice you'd need to recreate the system
            try:
                # For now, we'll use the existing system
                # In a real implementation, you'd create new systems with different configs
                results = {}
                for dataset_name, dataset in datasets.items():
                    dataset_results = self.evaluate_dataset(dataset)
                    results[dataset_name] = dataset_results['overall_metrics']
                
                comparison_results[config_name] = results
                
            except Exception as e:
                logger.error(f"Error testing configuration {config_name}: {e}")
                comparison_results[config_name] = {'error': str(e)}
        
        return comparison_results


def load_gold_dataset(file_path: str) -> List[Dict[str, Any]]:
    """
    Load a gold standard dataset from file.
    
    Args:
        file_path: Path to the dataset file (JSON or YAML)
        
    Returns:
        List of question-answer pairs
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    
    if file_path.suffix.lower() == '.json':
        with open(file_path, 'r') as f:
            data = json.load(f)
    elif file_path.suffix.lower() in ['.yml', '.yaml']:
        import yaml
        with open(file_path, 'r') as f:
            data = yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    # Handle different dataset formats
    if isinstance(data, list):
        return data
    elif isinstance(data, dict) and 'questions' in data:
        return data['questions']
    elif isinstance(data, dict) and 'data' in data:
        return data['data']
    else:
        raise ValueError("Unsupported dataset format")


def create_sample_dataset() -> List[Dict[str, Any]]:
    """Create a sample gold standard dataset for testing."""
    return [
        {
            "question": "What is the main purpose of the AskAnything system?",
            "answers": [
                "The AskAnything system is designed to provide accurate, source-cited answers from document corpora using retrieval-augmented generation.",
                "AskAnything provides retrieval-augmented question answering with source citations."
            ],
            "category": "system_purpose"
        },
        {
            "question": "What types of documents can the system process?",
            "answers": [
                "The system can process Markdown, HTML, and PDF documents.",
                "Markdown, HTML, and PDF files are supported."
            ],
            "category": "document_types"
        },
        {
            "question": "How does the system handle document chunking?",
            "answers": [
                "Documents are chunked into 512-token passages with overlap for context preservation.",
                "The system uses intelligent chunking with 512-token chunks and overlap."
            ],
            "category": "chunking"
        }
    ]


def main():
    """Command-line interface for evaluation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate AskAnything QA system")
    parser.add_argument("--gold-set", required=True, help="Path to gold standard dataset")
    parser.add_argument("--results", help="Path to save evaluation results")
    parser.add_argument("--index-path", required=True, help="Path to FAISS index")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2", help="Embedding model")
    parser.add_argument("--qa-model", default="deepset/roberta-base-squad2", help="QA model")
    parser.add_argument("--generation-model", default="google/flan-t5-small", help="Generation model")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    try:
        # Load dataset
        dataset = load_gold_dataset(args.gold_set)
        logger.info(f"Loaded dataset with {len(dataset)} questions")
        
        # Create QA system
        from ..ingest.indexer import Indexer
        from ..ingest.embedder import Embedder
        from ..qa.retriever import Retriever
        from ..qa.reader import Reader
        from ..qa.generator import Generator
        
        embedder = Embedder(model_name=args.embedding_model)
        embedding_dim = embedder.get_embedding_dimension()
        
        indexer = Indexer(embedding_dim=embedding_dim)
        indexer.load(args.index_path)
        
        retriever = Retriever(indexer=indexer, embedder=embedder)
        reader = Reader(model_name=args.qa_model)
        generator = Generator(model_name=args.generation_model)
        
        qa_system = QASystem(
            retriever=retriever,
            reader=reader,
            generator=generator
        )
        
        # Create evaluator and run evaluation
        evaluator = Evaluator(qa_system)
        results = evaluator.evaluate_dataset(dataset, args.results)
        
        # Print summary
        print(f"\nEvaluation Summary:")
        print(f"Total Questions: {results['total_questions']}")
        print(f"Successful Predictions: {results['successful_predictions']}")
        print(f"Overall F1: {results['overall_metrics']['f1']:.3f}")
        print(f"Overall EM: {results['overall_metrics']['em']:.3f}")
        print(f"Average Confidence: {results['avg_confidence']:.3f}")
        print(f"Average Prediction Time: {results['avg_prediction_time']:.3f}s")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise


if __name__ == "__main__":
    main()
