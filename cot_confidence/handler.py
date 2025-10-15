"""
Main program for running LLM evaluation
"""

import json
import logging
import time
import argparse
import concurrent.futures
import os
from typing import Dict, List, Any, Optional
from pathlib import Path

from utils.config import get_config
from .models import generate_completion
from .database.vector_db import VectorDatabase
from .evaluation.evaluation import Evaluator
from utils.logger.conversation_logger import ConversationLogger
from utils.data_loader.dataset_loader import combine_datasets
from .database.sqlite_backup import SQLiteBackup
from cot_confidence.strategies.retrieve_save import RetrieveCoT
from .strategies import (
    ZeroShot,
    FewShotCoT,
    AutoReason,
    Baseline,
    DeepConf
)
# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_questions(file_path: str) -> List[Dict[str, Any]]:
    """
    Load question set

    Args:
        file_path (str): Question set file path

    Returns:
        List[Dict[str, Any]]: Question set
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            questions = json.load(f)
        logger.info(f"Loaded {len(questions)} questions")
        return questions
    except Exception as e:
        logger.error(f"Error loading question set: {e}")
        return []

def init_vector_db(questions: List[Dict[str, Any]], force_rebuild: bool = False) -> VectorDatabase:
    """
    Initialize vector database

    Args:
        questions (List[Dict[str, Any]]): Question set
        force_rebuild (bool): Whether to force rebuild

    Returns:
        VectorDatabase: Vector database instance
    """
    vector_db = VectorDatabase()
    
    # If force rebuild or database is empty, load questions
    if force_rebuild or len(vector_db.metadata) == 0:
        logger.info("Initializing vector database...")
        vector_db.clear()
        
        # Add questions one by one
        for q in questions:
            metadata = {k: v for k, v in q.items() if k != 'question'}
            vector_db.add_question(q['question'], metadata)
        
        logger.info(f"Vector database initialization completed, contains {len(vector_db.metadata)} questions")
    else:
        logger.info(f"Using existing vector database, contains {len(vector_db.metadata)} questions")

    return vector_db

def init_strategies(vector_db: VectorDatabase) -> Dict[str, Any]:
    """
    Initialize strategies

    Args:
        vector_db (VectorDatabase): Vector database instance

    Returns:
        Dict[str, Any]: Strategy dictionary
    """
    strategies = {
        # "baseline": Baseline(),
        # "zero_shot": ZeroShot(),
        # "few_shot": FewShotCoT(),
        # "auto_reason": AutoReason(),
        "deepconf": DeepConf()
    }

    logger.info(f"Initialized {len(strategies)} strategies")
    return strategies

def process_question_strategy(
    question: Dict[str, Any],
    strategy_name: str,
    strategy: Any,
    evaluator: Optional[Evaluator] = None,
    conversation_logger: Optional[ConversationLogger] = None,
    log_only: bool = False
) -> Dict[str, Any]:
    """
    Process single question and strategy combination

    Args:
        question (Dict[str, Any]): Question
        strategy_name (str): Strategy name
        strategy (Any): Strategy instance
        evaluator (Optional[Evaluator]): Evaluator instance
        conversation_logger (Optional[ConversationLogger]): Conversation logger instance
        log_only (bool): Whether to only log without evaluation

    Returns:
        Dict[str, Any]: Processing result
    """
    question_id = question["id"]
    question_text = question["question"]
    reference_answer = question.get("answer", question.get("reference_answer", ""))
    category = question.get("category", "")
    difficulty = question.get("difficulty", "")
    config = get_config()

    
    result = {
        "question_id": question_id,
        "strategy_name": strategy_name,
        "success": False,
        "error": None
    }
    
    try:
        # Generate prompt
        print('generate prompt:1111')
        prompt = strategy.generate_prompt(question_text)
        
        # Get model response
        model_to_use = getattr(strategy, 'model', config.LLM_MODEL)
        logger.info(f"    Using model: {model_to_use}")

        # Mock mode for testing
        mock_mode = os.environ.get("MOCK_MODE", "").lower() in ("true", "1", "yes")
        if mock_mode:
            logger.info("    Using mock mode")
            response = f"Mock response: Question {question_id}, Strategy {strategy_name}. Answer is: 42"
        else:
            # Actual API call
            try:
                response = generate_completion(prompt, model=model_to_use)
            except Exception as api_error:
                logger.error(f"    API call failed: {api_error}")
                # Don't use mock mode, raise exception directly
                raise api_error  # This will interrupt current processing, won't log to file

        # Process response
        try:
            processed_response = strategy.process_response(response)
            
            # Ensure processed_response is a dictionary
            if not isinstance(processed_response, dict):
                logger.warning(f"    Strategy {strategy_name} process_response did not return dictionary, wrapping as dictionary")
                processed_response = {
                    "full_response": response,
                    "answer": str(processed_response),
                    "has_reasoning": False
                }
            
            # Ensure necessary fields are included
            if "answer" not in processed_response:
                logger.warning(f"    Strategy {strategy_name} response missing answer field, setting to full response")
                processed_response["answer"] = response
                
            if "full_response" not in processed_response:
                processed_response["full_response"] = response
                
            if "has_reasoning" not in processed_response:
                processed_response["has_reasoning"] = False
                
            if "reasoning" not in processed_response:
                processed_response["reasoning"] = None
                
        except Exception as process_error:
            logger.error(f"    Failed to process response: {process_error}")
            # Provide default processing result
            processed_response = {
                "full_response": response,
                "answer": response,
                "has_reasoning": False,
                "reasoning": None
            }
        
        # If conversation logger exists, save conversation log
        if conversation_logger:
            conversation_logger.log_conversation(
                question=question_text,
                model_response=processed_response,
                strategy_name=strategy_name,
                question_id=question_id,
                reference_answer=reference_answer,
                question_category=category,
                question_difficulty=difficulty,
                metadata=processed_response.get("metadata") if isinstance(processed_response, dict) else None,
                model_name=model_to_use
            )
            logger.info(f"    Recorded conversation log")

        # If not log-only and evaluator exists, evaluate response
        if not log_only and evaluator:
            eval_result = evaluator.evaluate_answer(
                question=question_text,
                reference_answer=reference_answer,
                model_response=processed_response,
                strategy_name=strategy_name,
                question_id=question_id,
                question_category=category,
                question_difficulty=difficulty
            )
            
            logger.info(f"    Accuracy: {eval_result['metrics']['accuracy']['score']}")

            # If conversation logger exists, add evaluation results to log
            if conversation_logger:
                log_file = f"{conversation_logger.log_dir}/{strategy_name}/{question_id}-{int(time.time())}.json"
                # Try to find the most recently recorded log file
                log_files = list(Path(f"{conversation_logger.log_dir}/{strategy_name}").glob(f"{question_id}-*.json"))
                if log_files:
                    # Sort by modification time, take the newest
                    log_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                    log_file = str(log_files[0])
                    
                    # Add evaluation results to log
                    accuracy_score = eval_result['metrics']['accuracy']['score']
                    accuracy_explanation = eval_result['metrics']['accuracy']['explanation']
                    
                    # Build other evaluation metrics
                    other_metrics = {}
                    for metric_name, metric_value in eval_result['metrics'].items():
                        if metric_name != 'accuracy':
                            other_metrics[metric_name] = metric_value
                    
                    # Add evaluation results to log
                    conversation_logger.add_evaluation_metrics(
                        log_file=log_file,
                        accuracy_score=accuracy_score,
                        accuracy_explanation=accuracy_explanation,
                        metrics=other_metrics
                    )
            
            result["success"] = True
            result["eval_result"] = eval_result
            
        else:
            # If only logging, also mark as successful
            result["success"] = True
            
    except Exception as e:
        logger.error(f"Error during processing: {e}")
        logger.exception("Detailed error:")
        result["error"] = str(e)
    
    return result

def run_evaluation(
    questions: List[Dict[str, Any]], 
    strategies: Dict[str, Any],
    evaluator: Optional[Evaluator] = None,
    conversation_logger: Optional[ConversationLogger] = None,
    strategy_filter: Optional[List[str]] = None,
    question_filter: Optional[List[str]] = None,
    max_questions: Optional[int] = None,
    log_only: bool = False,
    num_threads: int = 1,
    sqlite_backup: Optional[SQLiteBackup] = None,
    dataset: str = None,
    model: str = None
) -> None:
    """
    Run evaluation

    Args:
        questions (List[Dict[str, Any]]): Question set
        strategies (Dict[str, Any]): Strategy dictionary
        evaluator (Optional[Evaluator]): Evaluator instance
        conversation_logger (Optional[ConversationLogger]): Conversation logger instance
        strategy_filter (Optional[List[str]]): Strategy filter
        question_filter (Optional[List[str]]): Question filter
        max_questions (Optional[int]): Maximum number of questions
        log_only (bool): Whether to only log conversations without evaluation
        num_threads (int): Number of threads for parallel processing of evaluation tasks
        sqlite_backup (Optional[SQLiteBackup]): SQLite backup instance
        dataset (str): Dataset name
        model (str): Model name
    """
    # Filter strategies
    if strategy_filter:
        filtered_strategies = {k: v for k, v in strategies.items() if k in strategy_filter}
    else:
        filtered_strategies = strategies
    
    logger.info(f"Will use {len(filtered_strategies)} strategies for evaluation")

    # Filter questions
    if question_filter:
        filtered_questions = [q for q in questions if q["id"] in question_filter]
    else:
        filtered_questions = questions
    
    # Limit number of questions
    if max_questions and max_questions < len(filtered_questions):
        filtered_questions = filtered_questions[:max_questions]
    
    logger.info(f"Will evaluate {len(filtered_questions)} questions")

    # Start evaluation
    total_questions = len(filtered_questions)
    total_strategies = len(filtered_strategies)
    total_evaluations = total_questions * total_strategies
    
    if log_only:
        logger.info(f"Starting to generate and record conversation logs, total {total_evaluations} conversations")
    else:
        logger.info(f"Starting evaluation, total {total_evaluations} evaluations")

    start_time = time.time()
    
    # Decide whether to use multi-threading
    if num_threads <= 1:
        # Single-threaded processing
        logger.info("Using single-threaded processing for evaluation tasks")

        for i, question in enumerate(filtered_questions):
            question_id = question["id"]
            logger.info(f"Processing question {i+1}/{total_questions}: {question_id}")

            for strategy_name, strategy in filtered_strategies.items():
                logger.info(f"  Using strategy {strategy_name}")

                try:
                    result = process_question_strategy(
                        question=question,
                        strategy_name=strategy_name,
                        strategy=strategy,
                        evaluator=evaluator,
                        conversation_logger=conversation_logger,
                        log_only=log_only
                    )
                    
                    if result["success"]:
                        logger.info(f"Completed evaluation for question {question_id} using strategy {strategy_name}")
                    else:
                        logger.error(f"Evaluation failed for question {question_id} using strategy {strategy_name}: {result['error']}")
                except Exception as e:
                    # Check if it's an API call related error
                    if "API call failed" in str(e) or "account balance is insufficient" in str(e):
                        logger.warning(f"API call failed for question {question_id} using strategy {strategy_name}, skipping this evaluation: {e}")
                    else:
                        logger.error(f"Error processing question {question_id} using strategy {strategy_name}: {e}")
    else:
        # Multi-threaded processing
        logger.info(f"Using multi-threaded processing for evaluation tasks (threads: {num_threads})")

        # Create task list
        tasks = []
        for question in filtered_questions:
            for strategy_name, strategy in filtered_strategies.items():
                tasks.append((question, strategy_name, strategy))
        
        logger.info(f"Created {len(tasks)} evaluation tasks")

        # Use thread pool to process tasks
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
            # Submit all tasks
            future_to_task = {
                executor.submit(
                    process_question_strategy, 
                    question, strategy_name, strategy, 
                    evaluator, conversation_logger, log_only
                ): (question["id"], strategy_name) 
                for question, strategy_name, strategy in tasks
            }
            
            # Process completed tasks
            completed = 0
            for future in concurrent.futures.as_completed(future_to_task):
                question_id, strategy_name = future_to_task[future]
                try:
                    result = future.result()
                    if result["success"]:
                        logger.info(f"Completed evaluation for question {question_id} using strategy {strategy_name}")
                    else:
                        logger.error(f"Evaluation failed for question {question_id} using strategy {strategy_name}: {result['error']}")
                except Exception as e:
                    # Check if it's an API call related error
                    if "API call failed" in str(e) or "account balance is insufficient" in str(e):
                        logger.warning(f"API call failed for question {question_id} using strategy {strategy_name}, skipping this evaluation: {e}")
                    else:
                        logger.error(f"Error getting task result: {e}")

                completed += 1
                if completed % 10 == 0 or completed == len(tasks):
                    logger.info(f"Completed {completed}/{len(tasks)} evaluation tasks ({completed/len(tasks)*100:.1f}%)")

    # Calculate total elapsed time
    elapsed_time = time.time() - start_time
    logger.info(f"Processing completed, total time: {elapsed_time:.2f} seconds")

    # If not log-only and evaluator exists, print summary
    if not log_only and evaluator:
        # If SQLite backup instance exists, backup results
        if sqlite_backup and conversation_logger:
            session_id = conversation_logger.session_id
            try:
                logger.info(f"Backing up evaluation results to SQLite database, session ID: {session_id}")
                sqlite_backup.backup_all_results(evaluator.results, session_id, dataset, model)
                logger.info("Evaluation results backup completed")
            except Exception as e:
                logger.error(f"Error backing up evaluation results: {e}")

        # Print summary
        evaluator.print_summary()

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="LLM Evaluation Tool")
    parser.add_argument("--questions", type=str, default="data/questions.json", help="Question set file path")
    parser.add_argument("--vector-db-questions", type=str, help="Database (question set) file path for generating retrieval vectors")
    parser.add_argument("--rebuild-db", action="store_true", help="Rebuild vector database")
    parser.add_argument("--strategies", type=str, nargs="+", help="List of strategies to evaluate")
    parser.add_argument("--question-ids", type=str, nargs="+", help="List of question IDs to evaluate")
    parser.add_argument("--max-questions", type=int, help="Maximum number of questions")
    parser.add_argument("--summary-only", action="store_true", help="Only show summary, do not run evaluation")
    parser.add_argument("--log-only", action="store_true", help="Only record conversation logs, do not run evaluation")
    parser.add_argument("--session-id", type=str, help="Specify session ID, if not specified use current timestamp")
    parser.add_argument("--threads", type=int, default=1, help="Number of threads for parallel processing of evaluation tasks")

    # SQLite backup related parameters
    parser.add_argument("--sqlite-backup", action="store_true", help="Whether to enable SQLite backup")
    parser.add_argument("--sqlite-db", type=str, default="data/backup.db", help="SQLite database path")

    # Hugging Face dataset related parameters
    parser.add_argument("--use-hf-dataset", action="store_true", help="Use Hugging Face dataset")
    parser.add_argument("--hf-dataset", type=str, nargs="+",
                        choices=["livebench/math", "livebench/reasoning", "livebench/data_analysis"],
                        help="Hugging Face dataset names to use")
    parser.add_argument("--hf-split", type=str, default="test", help="Dataset split")
    parser.add_argument("--max-samples-per-dataset", type=int, help="Maximum samples per dataset")

    # Local JSON files and cache directory
    parser.add_argument("--local-json-dir", type=str, help="Local JSON file directory, if provided load from local instead of HF")
    parser.add_argument("--cache-dir", type=str, default="data/hf_datasets", help="HF dataset cache directory")
    parser.add_argument("--save-datasets", action="store_true", help="Whether to save HF datasets to local JSON files")
    parser.add_argument("--save-dir", type=str, default="data/processed_datasets",
                       help="Directory to save processed datasets to JSON files")

    # Vector database related parameters
    parser.add_argument("--vector-db-dir", type=str, default="data/vector_store",
                       help="Vector database directory")
    parser.add_argument("--separate-db", action="store_true",
                       help="Use separate vector database for each dataset (only effective when processing multiple datasets)")

    # Output and save related
    parser.add_argument("--result-prefix", type=str, help="Result file prefix for distinguishing different evaluation tasks")
    parser.add_argument("--model", type=str, help="Specify model name to use (for recording only)")

    args = parser.parse_args()

    # Initialize SQLite backup (if enabled)
    sqlite_backup = None
    if args.sqlite_backup:
        try:
            sqlite_backup = SQLiteBackup(db_path=args.sqlite_db)
            logger.info(f"SQLite backup enabled, database path: {args.sqlite_db}")
        except Exception as e:
            logger.error(f"Failed to initialize SQLite backup: {e}")
            sqlite_backup = None
    
    # Load question set for generating vector database
    vector_db_questions = None
    if args.vector_db_questions:
        vector_db_questions = load_questions(args.vector_db_questions)
        logger.info(f"Question set for vector database: {args.vector_db_questions}, total {len(vector_db_questions)} items")

    # Load test question set
    questions = None
    # If using HF dataset or local JSON dataset
    if args.use_hf_dataset and args.hf_dataset:
        # If multiple datasets provided and separate database required
        if len(args.hf_dataset) > 1 and args.separate_db:
            logger.info(f"Will evaluate {len(args.hf_dataset)} datasets separately, each dataset using independent vector database")

            # Run evaluation separately for each dataset
            for dataset_name in args.hf_dataset:
                # Set single dataset local directory and result prefix
                dataset_simple_name = dataset_name.split("/")[-1]
                if args.result_prefix:
                    result_prefix = f"{args.result_prefix}_{dataset_simple_name}"
                else:
                    result_prefix = dataset_simple_name
                
                logger.info(f"Starting evaluation for dataset: {dataset_name}, result prefix: {result_prefix}")

                # Load single dataset
                questions = combine_datasets(
                    [dataset_name], 
                    max_samples_per_dataset=args.max_samples_per_dataset,
                    cache_dir=args.cache_dir,
                    local_json_dir=args.local_json_dir,
                    save_dir=args.save_dir if args.save_datasets else None
                )
                
                if not questions:
                    logger.error(f"Failed to load dataset {dataset_name}, skipping evaluation")
                    continue
                
                # Initialize vector database for this dataset
                if args.vector_db_dir:
                    db_path = f"{args.vector_db_dir}_{dataset_simple_name}"
                else:
                    db_path = f"data/vector_store_{dataset_simple_name}"
                
                vector_db = VectorDatabase(db_path)
                
                # If force rebuild or database is empty, load questions
                if args.rebuild_db or len(vector_db.metadata) == 0:
                    logger.info(f"Initializing vector database {db_path}...")
                    vector_db.clear()
                    
                    # Add questions one by one
                    for q in questions:
                        metadata = {k: v for k, v in q.items() if k != 'question'}
                        vector_db.add_question(q['question'], metadata)
                    
                    logger.info(f"Vector database initialization completed, contains {len(vector_db.metadata)} questions")
                else:
                    logger.info(f"Using existing vector database {db_path}, contains {len(vector_db.metadata)} questions")

                # Initialize strategies
                strategies = init_strategies(vector_db)

                # Initialize evaluator and conversation logger
                evaluator = None if args.log_only else Evaluator(result_prefix=result_prefix)
                conversation_logger = ConversationLogger(result_prefix=result_prefix, sqlite_backup=sqlite_backup)

                # If session ID specified, set session ID
                if args.session_id:
                    conversation_logger.session_id = f"{args.session_id}_{dataset_simple_name}"

                # Run evaluation
                run_evaluation(
                    questions=questions,
                    strategies=strategies,
                    evaluator=evaluator,
                    conversation_logger=conversation_logger,
                    strategy_filter=args.strategies,
                    question_filter=args.question_ids,
                    max_questions=args.max_questions,
                    log_only=args.log_only,
                    num_threads=args.threads,
                    sqlite_backup=sqlite_backup,
                    dataset=dataset_name,
                    model=args.model
                )
            exit(1)  # Exit program after processing all datasets
        else:
            # Load all specified datasets
            questions = combine_datasets(
                args.hf_dataset, 
                max_samples_per_dataset=args.max_samples_per_dataset,
                cache_dir=args.cache_dir,
                local_json_dir=args.local_json_dir,
                save_dir=args.save_dir if args.save_datasets else None
            )
    else:
        # Not using HF dataset, load local question set
        questions = load_questions(args.questions)
        logger.info(f"Loaded question set from local: {args.questions}")

    if not questions or len(questions) == 0:
        logger.error("Failed to load question set, program exiting")
        return

    logger.info(f"Successfully loaded {len(questions)} questions")

    # Initialize vector database
    vector_db = VectorDatabase(args.vector_db_dir)

    # Determine if vector database needs to be rebuilt
    need_rebuild = args.rebuild_db or len(vector_db.metadata) == 0

    # Question set for generating vector database prioritizes vector_db_questions, otherwise use test set questions
    vector_questions = vector_db_questions if vector_db_questions is not None else questions

    if need_rebuild:
        logger.info("Initializing vector database...")
        vector_db.clear()
        for q in vector_questions:
            metadata = {k: v for k, v in q.items() if k != 'question'}
            vector_db.add_question(q['question'], metadata)
        logger.info(f"Vector database initialization completed, contains {len(vector_db.metadata)} questions")
    else:
        logger.info(f"Using existing vector database, contains {len(vector_db.metadata)} questions")

    # Initialize strategies
    strategies = init_strategies(vector_db)       # vector_db database is specialized knowledge storage database, not test set

    # If summary only, load existing results and print summary
    if args.summary_only:
        evaluator = Evaluator(result_prefix=args.result_prefix)
        evaluator.load_results()
        evaluator.print_summary()
        return
    
    # Initialize evaluator and conversation logger
    evaluator = None if args.log_only else Evaluator(result_prefix=args.result_prefix)
    conversation_logger = ConversationLogger(result_prefix=args.result_prefix, sqlite_backup=sqlite_backup)
    
    # If session ID specified, set session ID
    if args.session_id:
        conversation_logger.session_id = args.session_id
    
    # Determine dataset name
    dataset_name = args.hf_dataset[0] if args.hf_dataset else None
    
    # Run evaluation
    run_evaluation(
        questions=questions,
        strategies=strategies,
        evaluator=evaluator,
        conversation_logger=conversation_logger,
        strategy_filter=args.strategies,
        question_filter=args.question_ids,
        max_questions=args.max_questions,
        log_only=args.log_only,
        num_threads=args.threads,
        sqlite_backup=sqlite_backup,
        dataset=dataset_name,
        model=args.model
    )
    
    # Close SQLite connection
    if sqlite_backup:
        sqlite_backup.close()
