"""
Conversation logging module for storing model dialogues for later evaluation.
"""

import json
import time
import logging
import os
from typing import Dict, List, Any, Optional
from pathlib import Path

from utils.config import get_config

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ConversationLogger:
    """Conversation logger for storing model dialogues and later evaluation."""

    def __init__(self, log_dir: str = '', result_prefix: Optional[str] = None, sqlite_backup=None):
        """
        Initialize the conversation logger

        Args:
            log_dir (str): Directory to save logs
            result_prefix (Optional[str]): Result file prefix to distinguish different evaluation runs
            sqlite_backup: SQLite backup instance; if provided, logs will also be backed up to SQLite
        """
        config = get_config()
        log_dir = os.path.join(config.RESULT_PATH, "conversation_logs") if log_dir == '' else log_dir
        if result_prefix:
            log_dir = os.path.join(log_dir, result_prefix)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Current session ID (timestamp)
        self.session_id = str(int(time.time()))
        # Save prefix for SQLite backup
        self.result_prefix = result_prefix
        # SQLite backup instance
        self.sqlite_backup = sqlite_backup
        
        # If SQLite backup is present, create a session record
        if self.sqlite_backup:
            try:
                self.sqlite_backup.backup_session(
                    session_id=self.session_id,
                    result_prefix=result_prefix,
                    start_time=time.time()
                )
                logger.info(f"Created session record in SQLite: {self.session_id}")
            except Exception as e:
                logger.error(f"Failed to create session record in SQLite: {e}")

        logger.info(f"Started a new session: {self.session_id}")

    def log_conversation(
        self, 
        question: str, 
        model_response: Dict[str, Any],
        strategy_name: str,
        question_id: str,
        reference_answer: str = "",
        question_category: str = "",
        question_difficulty: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        model_name: str = None
    ) -> str:
        """
        Record a conversation log

        Args:
            question (str): The question
            model_response (Dict[str, Any]): Model answer, including answer and reasoning
            strategy_name (str): Strategy name
            question_id (str): Question ID
            reference_answer (str): Reference answer
            question_category (str): Question category
            question_difficulty (str): Question difficulty
            metadata (Optional[Dict[str, Any]]): Extra metadata
            model_name (str): Model name used

        Returns:
            str: Log file path
        """
        # Create strategy directory
        strategy_dir = self.log_dir / strategy_name
        strategy_dir.mkdir(exist_ok=True)
        
        # Build log object
        log_entry = {
            "question_id": question_id,
            "question": question,
            "reference_answer": reference_answer,
            "model_answer": model_response.get("answer", ""),
            "full_response": model_response.get("full_response", ""),
            "has_reasoning": model_response.get("has_reasoning", False),
            "reasoning": model_response.get("reasoning", None),
            "strategy": strategy_name,
            "category": question_category,
            "difficulty": question_difficulty,
            "timestamp": time.time(),
            "session_id": self.session_id,
            "evaluated": False
        }
        
        # Add model name (if provided)
        if model_name:
            log_entry["model_name"] = model_name
        
        # Add metadata (if provided)
        if metadata:
            log_entry["metadata"] = metadata
            logger.info(f"Added metadata to log with {len(metadata)} fields")

        # Log file name format: question_id-timestamp.json
        filename = f"{question_id}-{int(time.time())}.json"
        log_file = strategy_dir / filename
        
        # Save log
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(log_entry, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Conversation log saved: {log_file}")

        # If SQLite backup is available, also back up to SQLite
        if self.sqlite_backup:
            try:
                self.sqlite_backup.backup_conversation_log(log_entry)
                logger.info(f"Conversation log backed up to SQLite")
            except Exception as e:
                logger.error(f"Failed to back up conversation log to SQLite: {e}")

        return str(log_file)
    
    def get_unevaluated_logs(self, strategy_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get unevaluated conversation logs

        Args:
            strategy_name (Optional[str]): Strategy name; if None, fetch logs for all strategies

        Returns:
            List[Dict[str, Any]]: List of unevaluated logs
        """
        logs = []
        
        # If a strategy is specified, only search that strategy's directory
        if strategy_name:
            strategy_dirs = [self.log_dir / strategy_name]
        else:
            # Otherwise search all strategy directories
            strategy_dirs = [d for d in self.log_dir.iterdir() if d.is_dir()]
        
        # Traverse strategy directories
        for strategy_dir in strategy_dirs:
            if not strategy_dir.exists():
                continue
                
            # Traverse log files
            for log_file in strategy_dir.glob("*.json"):
                try:
                    with open(log_file, 'r', encoding='utf-8') as f:
                        log_entry = json.load(f)
                        
                    # Only return logs not yet evaluated
                    if not log_entry.get("evaluated", False):
                        # Add file path info
                        log_entry["log_file"] = str(log_file)
                        logs.append(log_entry)
                        
                except Exception as e:
                    logger.error(f"Error reading log file {log_file}: {e}")

        logger.info(f"Found {len(logs)} unevaluated conversation logs")
        return logs
    
    def mark_log_as_evaluated(self, log_file: str, evaluation_result: Dict[str, Any]) -> bool:
        """
        Mark a log as evaluated

        Args:
            log_file (str): Log file path
            evaluation_result (Dict[str, Any]): Evaluation result

        Returns:
            bool: Success flag
        """
        try:
            log_path = Path(log_file)
            
            # Read log file
            with open(log_path, 'r', encoding='utf-8') as f:
                log_entry = json.load(f)
            
            # Update evaluation status and result
            log_entry["evaluated"] = True
            log_entry["evaluation_result"] = evaluation_result
            log_entry["evaluation_timestamp"] = time.time()
            
            # Save updated log
            with open(log_path, 'w', encoding='utf-8') as f:
                json.dump(log_entry, f, ensure_ascii=False, indent=2)
            
            # If SQLite backup is available, update the record in SQLite
            if self.sqlite_backup:
                try:
                    self.sqlite_backup.backup_conversation_log(log_entry)
                    logger.info(f"Updated evaluation result in SQLite")
                except Exception as e:
                    logger.error(f"Failed to update evaluation result in SQLite: {e}")

            logger.info(f"Marked log as evaluated: {log_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error marking log {log_file} as evaluated: {e}")
            return False
    
    def get_logs_by_session(self, session_id: str) -> List[Dict[str, Any]]:
        """
        Get all logs for a specific session

        Args:
            session_id (str): Session ID

        Returns:
            List[Dict[str, Any]]: Log list
        """
        logs = []
        
        # If SQLite backup is available, prefer retrieving from SQLite
        if self.sqlite_backup:
            try:
                results = self.sqlite_backup.get_session_results(session_id)
                if results:
                    # Extract all evaluation results
                    for strategy, result_list in results.items():
                        if strategy not in ['timestamp', 'overall_metrics']:
                            logs.extend(result_list)
                    logger.info(f"Retrieved {len(logs)} logs for session {session_id} from SQLite")
                    return logs
            except Exception as e:
                logger.error(f"Failed to retrieve logs for session {session_id} from SQLite: {e}")

        # Fallback to filesystem
        for strategy_dir in [d for d in self.log_dir.iterdir() if d.is_dir()]:
            for log_file in strategy_dir.glob("*.json"):
                try:
                    with open(log_file, 'r', encoding='utf-8') as f:
                        log_entry = json.load(f)
                    if log_entry.get("session_id") == session_id:
                        log_entry["log_file"] = str(log_file)
                        logs.append(log_entry)
                except Exception as e:
                    logger.error(f"Error reading log file {log_file}: {e}")

        logger.info(f"Found {len(logs)} logs for session {session_id}")
        return logs
    
    def get_all_sessions(self) -> List[Dict[str, Any]]:
        """
        Get all sessions

        Returns:
            List[Dict[str, Any]]: Session info list
        """
        # If SQLite backup is available, prefer retrieving from SQLite
        if self.sqlite_backup:
            try:
                sessions = self.sqlite_backup.get_sessions()
                if sessions:
                    logger.info(f"Retrieved {len(sessions)} sessions from SQLite")
                    return sessions
            except Exception as e:
                logger.error(f"Failed to retrieve sessions from SQLite: {e}")

        # Fallback to filesystem
        session_ids = set()
        session_info = []
        
        for strategy_dir in [d for d in self.log_dir.iterdir() if d.is_dir()]:
            for log_file in strategy_dir.glob("*.json"):
                try:
                    with open(log_file, 'r', encoding='utf-8') as f:
                        log_entry = json.load(f)
                    session_id = log_entry.get("session_id")
                    if session_id and session_id not in session_ids:
                        session_ids.add(session_id)
                        session_data = {
                            "session_id": session_id,
                            "result_prefix": self.result_prefix,
                            "start_time": log_entry.get("timestamp")
                        }
                        session_info.append(session_data)
                except Exception as e:
                    logger.error(f"Error reading log file {log_file}: {e}")

        session_info.sort(key=lambda x: x.get("start_time", 0), reverse=True)
        logger.info(f"Found {len(session_info)} sessions")
        return session_info
    
    def add_evaluation_metrics(
        self, 
        log_file: str, 
        accuracy_score: float, 
        accuracy_explanation: str,
        metrics: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Add evaluation metrics to a log

        Args:
            log_file (str): Log file path
            accuracy_score (float): Accuracy score
            accuracy_explanation (str): Accuracy explanation
            metrics (Optional[Dict[str, Any]]): Other metrics

        Returns:
            bool: Success flag
        """
        try:
            log_path = Path(log_file)
            
            with open(log_path, 'r', encoding='utf-8') as f:
                log_entry = json.load(f)
            
            evaluation_result = {
                "accuracy": {
                    "score": accuracy_score,
                    "explanation": accuracy_explanation
                }
            }
            
            if metrics:
                for metric_name, metric_value in metrics.items():
                    evaluation_result[metric_name] = metric_value
            
            log_entry["evaluated"] = True
            log_entry["evaluation_result"] = evaluation_result
            log_entry["evaluation_timestamp"] = time.time()
            
            with open(log_path, 'w', encoding='utf-8') as f:
                json.dump(log_entry, f, ensure_ascii=False, indent=2)
            
            if self.sqlite_backup:
                try:
                    self.sqlite_backup.backup_conversation_log(log_entry)
                    logger.info(f"Updated evaluation metrics in SQLite")
                except Exception as e:
                    logger.error(f"Failed to update evaluation metrics in SQLite: {e}")

            logger.info(f"Added evaluation metrics to log: {log_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error adding evaluation metrics to log {log_file}: {e}")
            return False
