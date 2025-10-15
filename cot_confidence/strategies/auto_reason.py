"""
Auto-Reason Strategy Implementation
"""

import re
import logging
from typing import Dict, Any
from .base import BaseStrategy
from utils.config import get_config
from ..models import generate_reasoning_chain, generate_completion

# Configure logging
logger = logging.getLogger(__name__)

class AutoReason(BaseStrategy):
    """AutoReason strategy"""
    
    def __init__(self):
        """Initialize AutoReason strategy"""
        configs = get_config()
        config = configs.COT_STRATEGIES.get('auto_reason', {})
        super().__init__(
            name=config.get('name', "AutoReason"),
            description=config.get('description', "Use strong model to generate detailed reasoning chains"),
        )
        self.reasoning_prompt = config.get('reasoning_prompt', 
            "You will be given a problem and use it to break it down into a series of logical reasoning traces. Only write down the reasoning process, do not give the answer")
        self.reasoning_model = config.get('reasoning_model', configs.LLM_MODEL)
    
    def generate_prompt(self, question: str,question_id:str='') -> str:
        """
        Generate prompt
        
        Args:
            question (str): The question
            
        Returns:
            str: Generated prompt
        """
        # Use strong model to generate reasoning chain
        reasoning_chain = self._generate_reasoning_chain(question)
        
        # Save generated reasoning chain for use in process_response
        self._last_reasoning_chain = reasoning_chain
        
        # Build AutoReason prompt
        prompt = f"""
        {question}
        
        (Reasoning Chain:
        {reasoning_chain}
        )
        
        Please answer in English.
        """
        
        return prompt
    
    def _generate_reasoning_chain(self, question: str) -> str:
        """
        Generate reasoning chain for the question
        
        Args:
            question (str): The question
            
        Returns:
            str: Generated reasoning chain
        """
        config = get_config()
        # Build prompt template for generating reasoning chain
        prompt_template = f"{self.reasoning_prompt}\n\nQuestion: {{question}}\n\nPlease answer in English."
        
        # Generate reasoning chain
        try:
            reasoning_chain = generate_reasoning_chain(
                question=question,
                model=config.LLM_MODEL,
                prompt_template=prompt_template
            )
            return reasoning_chain
        except Exception as e:
            # If generation fails, return a simple reasoning chain
            return f"Reasoning Chain:\n1. Analyze the problem\n2. Identify key information\n3. Calculate the answer"
    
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
            "has_reasoning": True,  # Assume contains reasoning
            "reasoning": response.strip(),  # Use entire response as reasoning
            # Add metadata information
            "metadata": {
                "strategy_details": {
                    "name": self.name,
                    "description": self.description,
                    "reasoning_model": self.reasoning_model
                },
                "generated_reasoning_chain": getattr(self, "_last_reasoning_chain", "")
            }
        }
    
    def _extract_answer(self, response: str) -> str:
        reason, answer = self.extract_answer(response)
        return answer

    def _extract_reasoning(self, response: str) -> str:
        """
        Extract reasoning process from response
        
        Args:
            response (str): Model response
            
        Returns:
            str: Extracted reasoning process
        """
        # Try to match reasoning chain part
        reasoning_match = re.search(r'\(Reasoning Chain:(.*?)\)', response, re.DOTALL)
        if reasoning_match:
            return reasoning_match.group(1).strip()
        
        # If no explicit reasoning chain marker, try to extract all non-answer parts
        answer = self._extract_answer(response)
        if answer and answer in response:
            # Split response into multiple lines
            lines = response.strip().split('\n')
            
            # Find the line containing the answer
            answer_line_idx = -1
            for i, line in enumerate(lines):
                if answer in line:
                    answer_line_idx = i
                    break
            
            # If answer line found, extract all content before it as reasoning
            if answer_line_idx > 0:
                return '\n'.join(lines[:answer_line_idx]).strip()
        
        # If all above fail, return empty string
        return ""

