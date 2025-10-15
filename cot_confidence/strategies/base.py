"""
CoT Strategy Base Class
"""
import time
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple, Optional
from openai import OpenAI
import json
logger = logging.getLogger(__name__)
from cot_confidence import generate_completion
from cot_confidence.evaluation.evaluation_llm import evaluate_answer_by_llm
from utils.config import get_config
from utils.token_calculation import TikTokenCounter
from cot_confidence.models import get_client



class BaseStrategy(ABC):
    """CoT strategy base class"""

    def __init__(self, name: str, description: str, model: str='' ):
        """
        Initialize the strategy.

        Args:
            name (str): Strategy name
            description (str): Strategy description
            model (str): Model name to use
        """
        config = get_config()
        self.name = name
        self.description = description
        self.model = config.LLM_MODEL if model == '' else model
        self.token_counter = TikTokenCounter()
        self.embedding =config.EMBEDDING_MODEL_NAME #'Mathbert' #'bge-m3'
        print('embedding model:',config.EMBEDDING_MODEL_NAME)
        print('llm model base:',config.LLM_API_BASE)
        print('llm model',config.LLM_MODEL)

    @abstractmethod
    def generate_prompt(self, question: str) -> str:
        """
        Generate a prompt based on the question.

        Args:
            question (str): The question

        Returns:
            str: Generated prompt
        """
        pass
    
    @abstractmethod
    def process_response(self, response: str) -> Dict[str, Any]:
        """
        Process model response and extract key information.

        Args:
            response (str): Model response

        Returns:
            Dict[str, Any]: Processed response with answer and other information
        """
        pass


    def extract_answer(self, response: str) -> tuple:
        """
        Use an LLM to extract the reasoning process and the final answer from the response, retrying up to 3 times.
        Enhanced to handle empty or invalid API outputs robustly.

        Args:
            response (str): The full model response text.

        Returns:
            tuple: On success returns (reasoning, answer); after 3 failed attempts returns (None, None).
        """
        config = get_config()
        _,extract_client = get_client(config.LLM_MODEL)
        prompt_template = f"""
           You are an expert at parsing and structuring text.
           Your task is to extract the reasoning process and the final answer from the provided model response.

           The 'reasoning' should include all the steps, thoughts, and calculations that lead to the final answer.
           The 'answer' should be the final, concise result. For numerical answers, extract ONLY the number itself, stripping any extra text or punctuation (e.g., if the text says 'The final answer is 7.', the answer should be '7').

           Provide the output in a strict JSON format with two keys: "reasoning" and "answer". Do not add any text before or after the JSON object.

           ---
           Example Input:
           To solve for x in 3x + 5 = 17, first we subtract 5 from both sides, which gives us 3x = 12. Then, we divide both sides by 3. This results in x = 4.
           Final Answer: The number is 4.

           Example Output:
           {{
             "reasoning": "To solve for x in 3x + 5 = 17, first we subtract 5 from both sides, which gives us 3x = 12. Then, we divide both sides by 3. This results in x = 4.",
             "answer": "4"
           }}
           ---

           Model Response to Parse:
           {response}

           Please answer in English.
           """

        max_retries = 3
        for attempt in range(max_retries):
            try:
                completion = extract_client.chat.completions.create(
                    model=config.LLM_MODEL,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant designed to output JSON."},
                        {"role": "user", "content": prompt_template}
                    ],
                    temperature=0.1,
                    max_tokens=config.MODEL_TOKEN,
                    response_format={"type": "json_object"}

                )

                structured_output = completion.choices[0].message.content

                # Validate non-empty JSON-like response
                if not structured_output or not structured_output.strip().startswith('{'):
                    raise ValueError("LLM returned an empty or invalid (non-JSON) response.")

                # Clean markdown code fences if present
                if "```json" in structured_output:
                    structured_output = structured_output.replace("```json", "").replace("```", "").strip()

                data = json.loads(structured_output)

                reasoning = data.get("reasoning", "").strip()
                answer = data.get("answer", "").strip()

                logger.info(f"Attempt {attempt + 1} successful with reasoning")
                return reasoning, answer

            except (json.JSONDecodeError, ValueError, Exception) as e:
                logger.info(f"Attempt {attempt + 1} of {max_retries} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(1)

        logger.error("All 3 attempts to extract the answer failed.")
        return None, None

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert strategy to dictionary.

        Returns:
            Dict[str, Any]: Strategy dictionary
        """
        return {
            "name": self.name,
            "description": self.description,
            "model": self.model
        }

    def generate_and_extract_answer(self,prompt: str) -> Dict[str, Any]:
        response = generate_completion(prompt, model=self.model)
        return self.process_response(response)

    def generate_prompt_extract_answer(self, question: Dict) -> Dict[str, Any]:
        prompt = self.generate_prompt(question["question"],question["id"])

        response = self.generate_and_extract_answer(prompt)
        strategy_details = self.judge_strategy(response, question)
        strategy_details.update({
            'prompt_length': self.token_counter.count_tokens(prompt),
            'response_length':  self.token_counter.count_tokens(response["full_response"]),
            'llm_response': response['full_response'],
            'reasoning': response.get('reasoning',None),
        })
        return strategy_details

    def judge_strategy(self, llm_response: Dict,question: Dict) -> Dict[str, Any]:
        """
        Judge if the strategy answered the question correctly using an LLM-based evaluator.

        Args:
            question (str): The question
            llm_response (str): The answer generated by the model
        """
        model_answer = llm_response.get('answer', '').strip()
        reference_answer = question['answer'].strip()
        is_correct = evaluate_answer_by_llm(model_answer, reference_answer)
        return {'is_correct': is_correct, 'model_answer': model_answer, 'reference_answer': reference_answer}