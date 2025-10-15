# strategies/entropy_pruning.py
import json
from typing import List, Dict, Tuple, Optional, Union,Any

from utils.token_calculation import TikTokenCounter
from .build_complete_thinking_dataset import generate_single_answer as generate_annotated_answer
from .sort_step_entropy import score_mask_thinking_steps
from utils.config import get_config
from ... import return_generate_client


class EntropyPruningFunction():

    """
    An offline processing tool that generates CoTs with per-step entropy, and prunes steps
    based on entropy to create efficient datasets for other strategies (e.g., Few-Shot).
    """
    def __init__(self, model: str='' ):
        config = get_config()
        self.model = config.LLM_MODEL if model == '' else model
        _,self.client = return_generate_client(self.model)
        self.token_counter = TikTokenCounter()

    async def generate_and_annotate(
        self,
        question: str,
        solution: str,
        answers:  str,
        token_counter: TikTokenCounter = None
    ) -> Tuple[str, List[Dict]]:
        """
        Generate a full CoT for a single question and return steps with entropy scores.
        If solution/answers are provided, they can be used downstream for validation or metadata.
        Corresponds to the core functionality in `build_complete_thinking_dataset.py`.
        """

        full_answer, step_entropy_list = await generate_annotated_answer(
            self.client, question,solution,answers,self.model,token_counter
        )  # type: ignore
        # step_entropy_list is expected to be a list of dicts: {index, step, score}
        return full_answer, step_entropy_list

    def prune_and_build_cot(self, annotated_steps: List[Dict], mask_ratio: float = 0.8) -> str:
        """
        Prune steps based on entropy scores and build the compressed CoT string.
        Corresponds to the core functionality in `sort_step_entropy.py`.
        """
        # Note: score_mask_thinking_steps mutates the input list; pass a copy to be safe
        steps_copy = [step.copy() for step in annotated_steps]
        compressed_cot_str = score_mask_thinking_steps(steps_copy, mask_ratio)
        return compressed_cot_str

    async def process_data_for_cot(self, retrieved_question: Dict, mask_ratio: float = 0.05) -> Dict[str, Any]:
        """
        Process a single record to produce an optimized version containing a compressed CoT.

        Expected input keys in retrieved_question: 'question', and optionally 'solution', 'answer' or 'answers'.
        Returns an optimized record dictionary instead of writing to disk.
        """
        assert 'question' in retrieved_question, "retrieved_question must contain 'question' field"
        question: str = retrieved_question['question']
        solution: str = retrieved_question.get('solution')
        # Accept either a single 'answer' or a list under 'answers'
        answers:  str = retrieved_question.get('answer')

        # 1) Generate and annotate
        full_answer, annotated_steps =await self.generate_and_annotate(question, solution, answers, self.token_counter)
        # print('full_answer',full_answer)
        # print('annotated_steps',annotated_steps)
        # 2) Prune
        compressed_cot = self.prune_and_build_cot(annotated_steps, mask_ratio)

        # 3) Build optimized record (do not write to file here)
        optimized_record: Dict[str, Any] = {
            "question": question,
            "solution": solution,
            "expected_answer": answers,
            "full_cot_answer": full_answer,
            "compressed_cot": compressed_cot,
            # "annotated_steps": annotated_steps  # keep original annotations for analysis
        }

        # print("Optimized record generated (entropy pruning completed).")
        # print('Question is {} solution is {} answer is {}. '.format(question,solution,answers))
        # print('the Compressed_cot is {}'.format(compressed_cot))
        return optimized_record
