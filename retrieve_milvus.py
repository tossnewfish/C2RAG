"""
CoT Confidence Test Runner Script

This script is used to quickly test different CoT strategies using default vector database and test data.
"""
import pandas as pd
import os
import sys
import json
import logging
import time
from typing import Dict, List, Any, Optional
from pathlib import Path

from cot_confidence.strategies.retrieve_save import RetrieveCoT
from cot_confidence.evaluation.evaluation_llm import evaluate_answer_by_llm
from utils.config import update_config
from utils.data_loader.parquet_data_loader import combine_parquet_datasets

# Add project root directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


from cot_confidence.database.vector_db import VectorDatabase
from cot_confidence.evaluation.evaluation import Evaluator
from utils.logger.conversation_logger import ConversationLogger
from utils.data_loader.dataset_loader import combine_datasets

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('run_test.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)

def init_strategies(vector_db: VectorDatabase) -> Dict[str, Any]:
    """
    Initialize strategies

    Args:
        vector_db (VectorDatabase): Vector database instance

    Returns:
        Dict[str, Any]: Strategy dictionary
    """
    strategies = {

        "retrieve": RetrieveCoT(vector_db=vector_db),

    }

    logger.info(f"Initialized {len(strategies)} strategies")
    return strategies


def create_test_questions() -> List[Dict[str, Any]]:
    """
    Create a small test set of questions.

    Returns:
        List[Dict[str, Any]]: Test question list
    """


    # Example code to combine datasets from HuggingFace parquet format
    datasets_to_combine = [
        # "HuggingFaceH4/aime_2024",
        # "MathArena/aime_2025",
        "MathArena/hmmt_feb_2025",
        "MathArena/brumo_2025"
    ]

    combined_questions = combine_parquet_datasets(
        dataset_names=datasets_to_combine,
        save_dir="data/combined_parquet",  # Directory to store processed datasets
        split="train"
    )
    datasets_to_combine1 = [
        # "HuggingFaceH4/aime_2024",
        "MathArena/aime_2025",
        # "MathArena/hmmt_feb_2025",
        # "MathArena/brumo_2025"
    ]

    combined_questions1 = combine_parquet_datasets(
        dataset_names=datasets_to_combine1,
        save_dir="data/combined_parquet",  # Directory to store processed datasets
        split="train"
    )
    return combined_questions
    # return [combined_questions[0],combined_questions1[0]]



def load_or_create_vector_db(db_path: str = "data/vector_store_AceReason-Math") -> VectorDatabase:
    """
    Load or create a vector database.

    Args:
        db_path (str): Vector database path

    Returns:
        VectorDatabase: Vector database instance
    """

    # Try to load an existing vector database
    vector_db = VectorDatabase()
    return vector_db

def run_strategy_test(
    questions: List[Dict[str, Any]],
    strategies: Dict[str, Any],
    max_questions: int = 3,
    use_mock_mode: bool = False
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Run a quick test over the provided strategies.

    Args:
        questions (List[Dict[str, Any]]): Test question list
        strategies (Dict[str, Any]): Strategy dictionary
        max_questions (int): Maximum number of test questions
        use_mock_mode (bool): Whether to use mock mode

    Returns:
        Dict[str, List[Dict[str, Any]]]: Test results
    """
    # Set mock mode
    if use_mock_mode:
        os.environ["MOCK_MODE"] = "true"
        logger.info("Mock mode enabled, will use simulated responses for testing")
    else:
        os.environ.pop("MOCK_MODE", None)
        logger.info("Using real API mode")

    results = {}
    test_questions = questions[:max_questions] if max_questions > len(questions) else questions

    logger.info(f"Starting test of {len(strategies)} strategies, testing {len(test_questions)} questions per strategy")
    logger.info("=" * 80)

    # Initialize a conversation logger for this run
    conv_logger = ConversationLogger(result_prefix="strategy_test")

    for strategy_name, strategy in strategies.items():
        logger.info(f"\nTesting strategy: {strategy_name}")
        logger.info(f"Strategy description: {strategy.description}")
        logger.info("-" * 60)

        strategy_results = []

        for i, question in enumerate(test_questions, 1):
            logger.info(f"\nQuestion {i}/{len(test_questions)}: {question['question']}")
            logger.info(f"Reference answer: {question['answer']}")

            try:
                # Process question using the shared pipeline (also logs via ConversationLogger)
                # result = process_question_strategy(
                #     question=question,
                #     strategy_name=strategy_name,
                #     strategy=strategy,
                #     evaluator=None,  # No evaluator here; just testing
                #     conversation_logger=conv_logger,  # Log the conversation
                #     log_only=False
                # )

                # if result["success"]:
                if True:
                    # Also call strategy's quick generation/extraction to compute correctness and lengths
                    strategy_result = strategy.generate_prompt(question['question'],question['id'])
                    logger.info('Dealed the question by strategy directly')

            except Exception as e:
                logger.error(f"Error processing question: {e}")
    return True

def print_summary(results: Dict[str, List[Dict[str, Any]]]) -> None:
    """
    Print test results summary

    Args:
        results (Dict[str, List[Dict[str, Any]]]): Test results
    """
    logger.info("\n" + "=" * 80)
    logger.info("Test Results Summary")
    logger.info("=" * 80)

    print("\n📊 Test Results Summary")
    print("=" * 80)

    strategy_stats = []

    for strategy_name, strategy_results in results.items():
        correct_count = sum(1 for r in strategy_results if r.get('is_correct', False))
        total_count = len(strategy_results)
        accuracy = correct_count / total_count if total_count > 0 else 0

        avg_prompt_length = 0
        if strategy_results:
            prompt_lengths = [r.get('prompt_length', 0) for r in strategy_results if 'prompt_length' in r]
            avg_prompt_length = sum(prompt_lengths) / len(prompt_lengths) if prompt_lengths else 0

        strategy_stats.append({
            'name': strategy_name,
            'accuracy': accuracy,
            'correct': correct_count,
            'total': total_count,
            'avg_prompt_length': avg_prompt_length
        })

        print(f"\n🎯 Strategy: {strategy_name}")
        print(f"   Accuracy: {correct_count}/{total_count} = {accuracy:.2%}")
        print(f"   Average prompt length: {avg_prompt_length:.0f} characters")

        # Show incorrect questions
        errors = [r for r in strategy_results if not r.get('is_correct', False)]
        if errors:
            print(f"   ❌ Incorrect questions:")
            for error in errors:
                if 'error' in error:
                    print(f"      - {error['question_id']}: Processing error - {error['error']}")
                else:
                    print(f"      - {error['question_id']}: Wrong answer (Expected: {error.get('reference_answer', 'N/A')}, Got: {error.get('model_answer', 'N/A')})")

    # Sort by accuracy
    strategy_stats.sort(key=lambda x: x['accuracy'], reverse=True)

    print(f"\n🏆 Strategy Rankings (by accuracy):")
    for i, stats in enumerate(strategy_stats, 1):
        print(f"   {i}. {stats['name']}: {stats['accuracy']:.2%}")

    print("\n" + "=" * 80)

def save_results(results: Dict[str, List[Dict[str, Any]]], output_file: str = "test_results.json") -> None:
    """
    Save test results to file

    Args:
        results (Dict[str, List[Dict[str, Any]]]): Test results
        output_file (str): Output file path
    """
    try:
        # Ensure output directory exists
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Add timestamp
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        timestamped_file = output_path.stem + f"_{timestamp}" + output_path.suffix
        timestamped_path = output_path.parent / timestamped_file

        with open(timestamped_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        logger.info(f"Test results saved to: {timestamped_path}")
        print(f"💾 Test results saved to: {timestamped_path}")

    except Exception as e:
        logger.error(f"Error saving results: {e}")
        print(f"❌ Error saving results: {e}")

def main():
    """Main function"""
    print("🚀 CoT Confidence Strategy Test")
    print("=" * 80)

    try:
        # 1. Load or create vector database
        print("📚 Loading vector database...")
        vector_db = load_or_create_vector_db()

        # 2. Initialize strategies
        print("🧠 Initializing CoT strategies...")
        strategies = init_strategies(vector_db)

        # 3. Create test questions
        print("📝 Preparing test questions...")
        test_questions = create_test_questions()
        print('test questions length is {}'.format(len(test_questions)))
        print('test questions {}'.format(test_questions[0]))
        # 4. Run tests
        print("🔬 Starting strategy tests...")
        results = run_strategy_test(
            questions=test_questions,
            strategies=strategies,
            max_questions=3,  # Test first 3 questions for each strategy
            use_mock_mode=False  # Use real API mode by default
        )

        # 5. Show results summary
        # print_summary(results)

        # 6. Save results
        # save_results(results, "data/test_results.json")

        print("\n✅ Testing completed!")

    except Exception as e:
        logger.error(f"Error during testing: {e}")
        print(f"❌ Testing failed: {e}")
        raise

if __name__ == "__main__":
    main()

