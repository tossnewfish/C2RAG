"""
Few-Shot CoT Strategy Implementation
"""

import logging
from typing import Dict, Any
from .base import BaseStrategy
from utils.config import get_config
from .. import generate_completion
from ..database.vector_db import VectorDatabase
import json
import os
from utils.io_helpers import judge_cot_question

# Configure logging
logger = logging.getLogger(__name__)


class RetrieveCoT(BaseStrategy):
    """Few-shot CoT strategy"""

    def __init__(self, vector_db: VectorDatabase = None):
        """
        Initialize Few-shot CoT strategy

        Args:
            vector_db (VectorDatabase, optional): Vector database instance
        """
        configs = get_config()
        config = configs.COT_STRATEGIES.get('few_shot', {})
        super().__init__(
            name=config.get('name', "Few-shot CoT"),
            description=config.get('description',
                                   "Use vector database to retrieve similar questions and their answers as examples")
        )
        self.num_examples = config.get('num_examples', 2)

        self.vector_db = VectorDatabase()

    def generate_prompt(self, question: str,question_id:str='') -> str:
        """
        Generate prompt

        Args:
            question (str): The question

        Returns:
            str: Generated prompt
        """
        config = get_config()
        key = f"{self.model}_-_-_{self.embedding}_-_-_{question_id}"
        if judge_cot_question(key, config.RETRIEVE_JSON_PATH):
            logger.info(f"Question {question_id} already judged as CoT question, skipping retrieval.")
            return ''
        logger.info(f"Generating retrieve prompt for question: {question}")

        # Retrieve similar questions and their answers from vector database, excluding exact matches
        examples = self.vector_db.remote_get_similar_chains(question, initial_k=0,embedding_mode=self.embedding)
        logger.info(f"Retrieved {len(examples)} similar questions from vector database")
        # Store similar questions for metadata
        relevant_examples = []
        for i, item in enumerate(examples):
            relevant_examples.append({
                'question': item.get('question', ''),
                'solution': item.get('solution', ''),
                'score': item.get('score', 0),
                'distance': item.get('distance', 0),
                'answer': item.get('answer', '')
            })
            logger.info(f"Example {i}: {item.get('question', '')}:{item.get('score', None)}")
        try:
            logger.info('path is {}'.format(config.RETRIEVE_JSON_PATH))
            if relevant_examples and config.RETRIEVE_JSON_PATH:
                os.makedirs(os.path.dirname(config.RETRIEVE_JSON_PATH), exist_ok=True)
                store = {}
                if os.path.exists(config.RETRIEVE_JSON_PATH):
                    try:
                        with open(config.RETRIEVE_JSON_PATH, 'r', encoding='utf-8') as fh:
                            store = json.load(fh) or {}
                    except Exception:
                        store = {}

                # Key format requested: {self.model}_{self.embedding}_{question}
                store[key] = relevant_examples
                with open(config.RETRIEVE_JSON_PATH, 'w', encoding='utf-8') as fh:
                    json.dump(store, fh, ensure_ascii=True, indent=4)
                logger.info(f"Saved {len(relevant_examples)} relevant_examples to {config.RETRIEVE_JSON_PATH} under key {key}")
        except Exception as e:
            logger.warning(f"Failed to persist relevant_examples to {config.RETRIEVE_JSON_PATH}: {e}")

        logger.debug("Few-shot prompt generation completed")
        return ''

    def _call_llm_for_relevance(self, example_q: str, example_solution: str, target_q: str) -> bool:
        """
        调用LLM判断example_q是否与target_q相关

        Args:
            example_q (str): 示例问题
            example_solution (str): 示例问题的解答
            target_q (str): 目标问题

        Returns:
            bool: 是否相关
        """
        # 示例LLM调用代码
        llm_input = f"Determine if the following example solution is strong relevant to the target question and could help solve the target question.\n\nExample: to solve the problem: {example_q} the solution is {example_solution} or not\n. Target: {target_q}\n\nAnswer 'yes' or 'no'."
        # logger.debug(f"Calling LLM for relevance check with input: {llm_input}")
        llm_response = generate_completion(llm_input, self.model, 0.1)  # 假设self.llm是一个LLM实例
        logger.debug(f"LLM response: {llm_response}")
        # 解析LLM响应
        if "yes" in llm_response.lower():
            return True
        return False

    def process_response(self, response: str) -> Dict[str, Any]:
        """
        Process model response

        Args:
            response (str): Model response

        Returns:
            Dict[str, Any]: Processed response with answer and other information
        """
        logger.debug("Processing model response")

        # Extract answer
        extracted_answer = self._extract_answer(response)

        return {
            "full_response": response,
            "answer": extracted_answer,  # Use extracted answer
            "has_reasoning": True,  # Assume may contain reasoning
            "reasoning": response.strip(),  # Use entire response as reasoning
            # Add metadata
            "metadata": {
                "strategy_details": {
                    "name": self.name,
                    "description": self.description,
                    "num_examples": self.num_examples
                },
                "similar_questions": getattr(self, "_last_similar_questions", [])
            }
        }

    def _extract_answer(self, response: str) -> Dict[str, Any]:
        reason, answer = self.extract_answer(response)
        return answer
