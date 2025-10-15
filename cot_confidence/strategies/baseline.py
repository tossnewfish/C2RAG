"""
Baseline Strategy (No CoT) Implementation
"""

import re
import logging
from typing import Dict, Any
from .base import BaseStrategy
from utils.config import get_config

# Configure logging
logger = logging.getLogger(__name__)


class Baseline(BaseStrategy):
    """Baseline strategy (No CoT)"""

    def __init__(self):
        """Initialize Baseline strategy"""
        configs = get_config()
        config = configs.COT_STRATEGIES.get('baseline', {})
        super().__init__(
            name=config.get('name', "Baseline (No CoT)"),
            description=config.get('description', "Ask the model directly without adding any CoT prompts"),
        )

    def generate_prompt(self, question: str,question_id:str='') -> str:
        """
        Generate prompt

        Args:
            question (str): The question

        Returns:
            str: Generated prompt
        """
        logger.info(f"Generating Baseline prompt for question: {question_id}")
        logger.info("Baseline strategy does not add any CoT prompts")

        # Return the question directly without adding any CoT prompts
        return f"{question}\n\nPlease answer in English."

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
            "has_reasoning": False,
            "reasoning": None,
            # Add metadata
            "metadata": {
                "strategy_details": {
                    "name": self.name,
                    "description": self.description
                }
            }
        }

    def _extract_answer(self, response: str) -> str:
        reason, answer = self.extract_answer(response)
        return answer
