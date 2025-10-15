"""
Few-Shot CoT Strategy Implementation
"""
import asyncio
import json,os
import re
import logging
from typing import Dict, Any, List, Tuple
from utils.io_helpers import save_cot_data, read_cot_store

from .base import BaseStrategy
from utils.config import get_config
from .cot_compression.entropy_pruning import EntropyPruningFunction
from .. import generate_completion
from ..database.vector_db import VectorDatabase

# Configure logging
logger = logging.getLogger(__name__)

class FewShotCoT(BaseStrategy):
    """Few-shot CoT strategy"""

    def __init__(self):
        """
        Initialize Few-shot CoT strategy

        Args:
            vector_db (VectorDatabase, optional): Vector database instance
        """
        configs = get_config()
        config = configs.COT_STRATEGIES.get('few_shot', {})
        super().__init__(
            name=config.get('name', "Few-shot CoT"),
            description=config.get('description', "Use vector database to retrieve similar questions and their answers as examples")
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
        cot_strategy = EntropyPruningFunction()
        logger.info(f"Generating Few-shot prompt for question: {question_id}")
        store = {}
        if os.path.exists(config.RETRIEVE_JSON_PATH):
            try:
                with open(config.RETRIEVE_JSON_PATH, 'r', encoding='utf-8') as fh:
                    store = json.load(fh) or {}
            except Exception:
                store = {}
        key = f"{self.model}_-_-_{self.embedding}_-_-_{question_id}"

        relevant_examples = store.get(key,[])
        num_valid = self.num_examples if len(relevant_examples) > self.num_examples else len(relevant_examples)
        # Build Few-shot prompt
        prompt = ""
        # 仅添加相关性高的examples的前几个examples
        for i, ex in enumerate(relevant_examples[:num_valid]):
            example_q = ex.get('question', '')
            try:
                # Get the currently running event loop
                loop = asyncio.get_running_loop()
                # Run the async function and wait for it to complete
                compressed_cot = loop.run_until_complete(cot_strategy.process_data_for_cot(ex))
            except RuntimeError:
                # Fallback if no loop is running (see simpler method below)
                compressed_cot = asyncio.run(cot_strategy.process_data_for_cot(ex))
            cot_data = {key: compressed_cot}
            save_cot_data(cot_data)
            # result =  await cot_strategy.process_data_for_cot(item)
            prompt += f"For Question: {example_q}\nSolution: {compressed_cot['compressed_cot']}\n\n"
            logger.debug(f"Added relevant example #{i + 1} to prompt")
        # Add target question
        prompt += f"Q: {question}\nA: Let's think step by step.\n\nPlease answer in English."
        return prompt


    def _call_llm_for_relevance(self, example_q: str,example_solution:str, target_q: str) -> bool:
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
        llm_response = generate_completion(llm_input,self.model,0.1)  # 假设self.llm是一个LLM实例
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
        reason,answer = self.extract_answer(response)
        return answer
