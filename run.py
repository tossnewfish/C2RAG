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
from utils.config import update_config
from cot_confidence.evaluation.evaluation_llm import evaluate_answer_by_llm
from utils.data_loader.parquet_data_loader import combine_parquet_datasets

# Add project root directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from cot_confidence.handler import (
    load_questions,
    init_vector_db,
    init_strategies,
    process_question_strategy
)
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

def create_test_questions() -> List[Dict[str, Any]]:
    """
    Create a small test set of questions.

    Returns:
        List[Dict[str, Any]]: Test question list
    """
    # file_path = r"C:\Users\Legion\Downloads\train-00000-of-00020.parquet"
    # df = pd.read_parquet(file_path)
    # if df.empty:
    #     print("文件为空，无法提取数据。")
    #     return
    #
    # elements_to_process = df.head(1)  # 仅处理前5行以节省时间
    #
    # print(f"--- 正在从文件 '{file_path}' 中提取内容 ---\n")
    #
    # from test import get_one_item
    # results = []
    # for index, row in elements_to_process.iterrows():
    #     print(f"--- 正在处理第 {index + 1} 条数据 ---")
    #     item = get_one_item(row)
    #     if not item:
    #         print("未找到有效解题过程，跳过。")
    #         continue
    #     item["id"]=f"test_{index+1}"
    #     # item["question"] = "\sqrt{x^2 + 2x - 4} < x, then solve x"
    #     results.append(item)
    # return results

    test_questions = [
        {
            "id": "test_001",
            "question": "Three times a number plus 5 equals 17. What is the number?",
            "answer": "4",
            "reference_answer": "4",
            "category": "algebra",
            "difficulty": "easy"
        },
        {
            "id": "test_002",
            "question": "John has 15 apples. He gave 3 apples to Mary and 5 apples to Tom. How many apples does John have left?",
            "answer": "7",
            "reference_answer": "7",
            "category": "arithmetic",
            "difficulty": "easy"
        },
        {
            "id": "test_003",
            "question": "A rectangle has a length of 8 meters and a width of 5 meters. What is its perimeter in meters?",
            "answer": "26",
            "reference_answer": "26",
            "category": "geometry",
            "difficulty": "medium"
        },
        {
            "id": "test_004",
            "question": "If today is Wednesday, what day of the week will it be 100 days from now?",
            "answer": "Friday",
            "reference_answer": "Friday",
            "category": "logic",
            "difficulty": "medium"
        },
        {
            "id": "test_005",
            "question": "A class has 30 students, of which 60% are boys. How many girls are there?",
            "answer": "12",
            "reference_answer": "12",
            "category": "percentage",
            "difficulty": "medium"
        }
    ]

    # Return a small subset for quick tests
    # return test_questions[:2]

    # Example code to combine datasets from HuggingFace parquet format
    datasets_to_combine = [
        "HuggingFaceH4/aime_2024",
        "MathArena/aime_2025",
        "MathArena/hmmt_feb_2025",
        "MathArena/brumo_2025"
    ]

    combined_questions = combine_parquet_datasets(
        dataset_names=datasets_to_combine,
        save_dir="data/combined_parquet",  # Directory to store processed datasets
        split="train"
    )
    return combined_questions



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
    use_mock_mode: bool = False,
    run_index = 0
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
                    strategy_result = strategy.generate_prompt_extract_answer(question)
                    logger.info(f"Evaluation result: {'Correct' if strategy_result['is_correct'] else 'Incorrect'}")

                    strategy_results.append({
                        "question_id": question["id"],
                        "run_index": run_index,
                        "question": question["question"],
                        "reference_answer": question["answer"],
                        "model_answer": strategy_result.get("model_answer", ""),
                        "is_correct": strategy_result.get("is_correct", False),
                        "processed_response": strategy_result.get("prompt_length", 0),
                        "prompt_length": strategy_result.get("response_length", 0),
                        'llm_response': strategy_result.get('llm_response', ''),
                        'reasoning': strategy_result.get('reasoning', ''),
                        'extra_info': strategy_result.get('extra_info','')
                    })

                # else:
                #     logger.error(f"Processing failed: {result.get('error', 'Unknown error')}")
                #     strategy_results.append({
                #         "question_id": question["id"],
                #         "question": question["question"],
                #         "error": result.get('error', 'Unknown error'),
                #         "is_correct": False
                #     })

            except Exception as e:
                logger.error(f"Error processing question: {e}")
                strategy_results.append({
                    "run_index": run_index,
                    "question_id": question["id"],
                    "question": question["question"],
                    "error": str(e),
                    "is_correct": False
                })

        results[strategy_name] = strategy_results

        # Calculate accuracy for this strategy
        correct_count = sum(1 for r in strategy_results if r.get('is_correct', False))
        accuracy = correct_count / len(strategy_results) if strategy_results else 0
        logger.info(f"\nStrategy '{strategy_name}' testing completed")
        logger.info(f"Accuracy: {correct_count}/{len(strategy_results)} = {accuracy:.2%}")

    return results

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

def main(run_index = 0):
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

        # 4. Run tests
        print("🔬 Starting strategy tests...")
        results = run_strategy_test(
            questions=test_questions,
            strategies=strategies,
            max_questions=3,  # Test first 3 questions for each strategy
            use_mock_mode=False , # Use real API mode by default
            run_index=run_index
        )

        # 5. Show results summary
        print_summary(results)

        # 6. Save results
        save_results(results, "data/test_results.json")

        print("\n✅ Testing completed!")

    except Exception as e:
        logger.error(f"Error during testing: {e}")
        print(f"❌ Testing failed: {e}")
        raise

if __name__ == "__main__":
      main(index = 0)
