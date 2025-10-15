"""
Zero-Shot CoT Strategy Implementation
"""

import re
import logging
from typing import Dict, Any
from .base import BaseStrategy
from utils.config import get_config

# Configure logging
logger = logging.getLogger(__name__)

class ZeroShot(BaseStrategy):
    """Zero-shot CoT strategy"""

    def __init__(self):
        """Initialize Zero-shot strategy"""
        configs = get_config()
        config = configs.COT_STRATEGIES.get('zero_shot', {})
        model = config.get('model', configs.LLM_MODEL)
        super().__init__(
            name=config.get('name', "Zero-shot CoT"),
            description=config.get('description', "Add 'Let's think step by step.' at the end of the prompt"),
            model=model
        )
        self.prompt_suffix = config.get('prompt_suffix', "Let's think step by step.")
    
    def generate_prompt(self, question: str, question_id:str='') -> str:
        """
        Generate prompt

        Args:
            question (str): The question

        Returns:
            str: Generated prompt
        """
        logger.info(f"Generating Zero-shot CoT prompt for question: {question_id}")
        logger.info(f"Using prompt suffix: {self.prompt_suffix}")

        # Add prompt suffix after the question
        prompt = f"{question}\n{self.prompt_suffix}\nPlease answer in English."

        logger.info("Zero-shot CoT prompt generation completed")
        return prompt
    
    def process_response(self, response: str) -> Dict[str, Any]:
        """
        Process model response

        Args:
            response (str): Model response

        Returns:
            Dict[str, Any]: Processed response with answer and other information
        """
        logger.debug("Processing model response")

        # Extract reasoning process and answer
        reasoning, answer = self._extract_reasoning_and_answer(response)

        return {
            "full_response": response,
            "answer": answer,  # Use extracted answer
            "has_reasoning": True,
            "reasoning": reasoning,
            # Add metadata
            "metadata": {
                "strategy_details": {
                    "name": self.name,
                    "description": self.description,
                    "prompt_suffix": self.prompt_suffix
                }
            }
        }

    def _extract_reasoning_and_answer(self, response: str) -> tuple[str, str]:
        reason,answer = self.extract_answer(response)
        return reason, answer