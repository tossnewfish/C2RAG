"""
DeepConf Strategy Implementation - Confidence-based Reasoning Optimization

Confidence-based Chain of Thought strategy that improves reasoning quality by calculating three levels of confidence:
- Token-level confidence (C_i): Based on top-k logprobs for individual token confidence calculation
- Group-level confidence (C_g): Using sliding window to calculate average confidence for token groups
- Trace-level confidence (C_t): Overall confidence for the entire reasoning trace
"""
import asyncio
import json
import re
import inspect
import logging
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from .base import BaseStrategy
from utils.config import get_config
from ..models import generate_completion
from ..database.vector_db import VectorDatabase
from .cot_compression.entropy_pruning import EntropyPruningFunction
import os
from concurrent.futures import TimeoutError as FutureTimeoutError
from utils.io_helpers import save_cot_data,judge_cot_question,read_cot_question_value
# Configure logging
logger = logging.getLogger(__name__)

class DeepConf(BaseStrategy):
    """DeepConf Strategy - Confidence-based reasoning optimization"""

    def __init__(self):
        """Initialize DeepConf strategy"""
        configs = get_config()
        config = configs.COT_STRATEGIES.get('deepconf', {})
        super().__init__(
            name=config.get('name', "DeepConf"),
            description=config.get('description', "Confidence-based reasoning optimization strategy, calculating token, group, and trace three levels of confidence"),

        )

        # DeepConf specific parameters
        self.k_top_tokens = config.get('k_top_tokens', 5)  # top-k tokens for confidence calculation
        self.window_size = config.get('window_size', 3)    # sliding window size for group confidence
        self.confidence_threshold = config.get('confidence_threshold', 0.75)  # confidence threshold
        self.max_reasoning_steps = config.get('max_reasoning_steps', 5)  # maximum reasoning steps
        self.batch_size = config.get('batch_size', 3)  # number of generations per question

        # Store the latest confidence calculation results
        self._last_confidence_metrics = {}
        self.num_examples = config.get('num_examples', 2)
        self.vector_db = VectorDatabase()
        logger.info(f"Initialized DeepConf strategy - k={self.k_top_tokens}, window_size={self.window_size}, batch_size={self.batch_size}")

    def generate_prompt(self, question: str,question_id:str='') -> str:
        """
        Generate DeepConf prompt

        Args:
            question (str): The question

        Returns:
            str: Generated prompt
        """
        config = get_config()
        logger.info(f"Generating DeepConf prompt for question: {question_id}")
        cot_strategy = EntropyPruningFunction()
        store = {}
        if os.path.exists(config.RETRIEVE_JSON_PATH):
            try:
                with open(config.RETRIEVE_JSON_PATH, 'r', encoding='utf-8') as fh:
                    store = json.load(fh) or {}
            except Exception:
                store = {}
        key = f"{self.model}_-_-_{self.embedding}_-_-_{question_id}"
        prompt = ""
        if judge_cot_question(key)==False:
            print("生成新的cot过程")
            relevant_examples = store.get(key, [])
            num_valid = min(self.num_examples, len(relevant_examples))
            # Build Few-shot prompt

            compressed_cot_list = []
            # 仅添加相关性高的examples的前几个examples
            for i, ex in enumerate(relevant_examples[:num_valid]):
                example_q = ex.get('question', '')
                try:
                    # 调用可能是 coroutine 或普通函数，先得到返回值/协程对象
                    maybe_coro = cot_strategy.process_data_for_cot(ex)

                    if inspect.iscoroutine(maybe_coro):
                        try:
                            # 尝试在已有正在运行的 loop 上以线程安全方式提交（适用于 loop 在另一个线程运行的情况）
                            # 没有运行中的 loop，安全地使用 asyncio.run
                            compressed_cot = asyncio.run(maybe_coro)
                        except RuntimeError:
                            continue
                        except FutureTimeoutError:
                            logger.exception("Timeout when waiting for cot_strategy.process_data_for_cot to finish")
                            continue
                        except Exception as e:
                            logger.exception("Error running coroutine for example %s: %s", example_q, e)
                            continue
                    else:
                        # 不是协程，直接就是返回值
                        compressed_cot = maybe_coro

                    # 兼容返回类型：list / dict / str
                    if isinstance(compressed_cot, list):
                        if not compressed_cot:
                            logger.warning("Compressed CoT returned an empty list for question: %s", example_q)
                            continue
                        # 尝试使用第一个元素（如果是 dict）
                        first = compressed_cot[0]
                        if isinstance(first, dict) and 'compressed_cot' in first:
                            entry = first
                        else:
                            # 如果列表元素不是期望结构，记录并跳过
                            logger.warning("Unexpected list element structure for question %s: %s", example_q,
                                           type(first))
                            continue
                    elif isinstance(compressed_cot, dict):
                        entry = compressed_cot
                    elif isinstance(compressed_cot, str):
                        # 如果只是字符串，则包装为 dict，保持后续代码兼容
                        entry = {'compressed_cot': compressed_cot, 'question': example_q}
                    else:
                        logger.warning("Unexpected compressed_cot type for question %s: %s", example_q,
                                       type(compressed_cot))
                        continue

                    # 安全访问字段
                    compressed_text = entry.get('compressed_cot')
                    if not compressed_text:
                        logger.warning("No 'compressed_cot' found for question %s, entry: %s", example_q, entry)
                        continue

                    compressed_cot_list.append(entry)
                    this_prompt = f"For Question: {example_q}\nSolution: {compressed_text}\n\n"
                    if self.token_counter.count_tokens(prompt+this_prompt) < int(config.MODEL_TOKEN):
                        prompt +=this_prompt
                    logger.debug(f"Added relevant example {i + 1} to prompt")

                except IndexError as e:
                    logger.exception("IndexError while processing example %s: %s", example_q, e)
                    continue
                except Exception as e:
                    logger.exception("Error processing example %s: %s", example_q, e)
                    continue
        else:
            print("从数据集中加载的相关解题过程如下：\n")
            compressed_cot_list = read_cot_question_value(key)
            num_valid =  min(self.num_examples, len(compressed_cot_list))
            for i, ex in enumerate(compressed_cot_list[:num_valid]):
                this_prompt= f"For Question: {ex['question']}\nSolution: {ex['compressed_cot']}\n\n"
                if self.token_counter.count_tokens(prompt + this_prompt) < int(config.MODEL_TOKEN):
                    prompt += this_prompt
                logger.debug(f"Added relevant example #{i + 1} to prompt")
        save_cot_data({key: compressed_cot_list}) # Save the compressed CoT data for future reference
        # DeepConf prompt template, guiding the model for step-by-step reasoning and expressing confidence
        prompt_template = """Based on above Cot process, please carefully analyze the following question and solve it using step-by-step reasoning. During the reasoning process, please express your confidence in each reasoning step.
                            Question: {question}
                            Please answer in the following format:
                            Reasoning Steps:
                            1. [Analyze key information in the problem]
                            2. [Determine the solution method]
                            3. [Step-by-step calculation or reasoning]
                            4. [Verify the reasonableness of the answer]
                            Final Answer: [Your answer]
                            Please answer in English.
                            """

        prompt =prompt + prompt_template.format(question=question)

        logger.info("DeepConf prompt generation completed")
        return prompt

    def compute_token_confidence(self, logprobs_content: List[Dict], k: int = None) -> List[float]:
        """
        Calculate token-level confidence (C_i)

        Args:
            logprobs_content: logprobs content
            k: number of top-k tokens

        Returns:
            List[float]: token confidence list
        """
        if k is None:
            k = self.k_top_tokens

        token_confs = []
        if not logprobs_content:
            return token_confs

        for token_info in logprobs_content:
            top_logprobs = token_info.get('top_logprobs', [])
            if not top_logprobs:
                # If no top_logprobs, use single logprob
                logprob = token_info.get('logprob')
                if logprob is not None:
                    token_confs.append(round(-logprob, 4))
                continue

            # Take top-k logprobs and calculate average negative log probability
            k_logprobs = [lp['logprob'] for lp in top_logprobs[:k]]
            if k_logprobs:
                avg_neg_logprob = -np.mean(k_logprobs)
                token_confs.append(round(avg_neg_logprob, 4))

        return token_confs

    def compute_group_confidence(self, token_confs: List[float], window_size: int = None) -> List[float]:
        """
        Calculate group-level confidence (C_g) - using sliding window

        Args:
            token_confs: token confidence list
            window_size: window size

        Returns:
            List[float]: group confidence list
        """
        if window_size is None:
            window_size = self.window_size

        if not token_confs or len(token_confs) < window_size:
            return [float(np.mean(token_confs))] if token_confs else [0.0]

        group_confs = []
        for i in range(len(token_confs) - window_size + 1):
            window = token_confs[i:i + window_size]
            group_confs.append(float(np.mean(window)))

        return group_confs

    def compute_trace_confidence(self, token_confs: List[float]) -> float:
        """
        Calculate trace-level confidence (C_t) - overall confidence for the entire sequence

        Args:
            token_confs: token confidence list

        Returns:
            float: trace confidence
        """
        if not token_confs:
            return 0.0

        # Use weighted average, giving higher weight to the latter half of the sequence
        if len(token_confs) > 1:
            weights = np.linspace(1, 2, len(token_confs))  # linearly increasing weights
            trace_conf = float(np.average(token_confs, weights=weights))
        else:
            trace_conf = float(token_confs[0])

        return round(trace_conf, 4)

    def extract_reasoning_steps(self, response: str) -> List[str]:
        """
        Extract reasoning steps from response

        Args:
            response: model response

        Returns:
            List[str]: reasoning steps list
        """
        steps = []

        # Look for reasoning steps section
        reasoning_section = ""
        if "Reasoning Steps:" in response:
            parts = response.split("Reasoning Steps:")
            if len(parts) > 1:
                reasoning_section = parts[1].split("Final Answer:")[0] if "Final Answer:" in parts[1] else parts[1]

        # Extract numbered steps
        step_pattern = r'(\d+)\.\s*(.+?)(?=\d+\.|$)'
        matches = re.findall(step_pattern, reasoning_section, re.DOTALL)

        for step_num, step_content in matches:
            cleaned_step = step_content.strip().replace('\n', ' ')
            if cleaned_step:
                steps.append(f"Step {step_num}: {cleaned_step}")

        return steps

    def extract_final_answer(self, response: str) -> str:
        reason, answer = self.extract_answer(response)
        return answer

    def extract_confidence_score(self, response: str) -> float:
        """
        Extract confidence score from response

        Args:
            response: model response

        Returns:
            float: confidence score (1-10)
        """
        # Look for confidence assessment
        confidence_patterns = [
            r"Confidence Assessment[:：]\s*(\d+(?:\.\d+)?)",
            r"Confidence[:：]\s*(\d+(?:\.\d+)?)",
            r"Confidence Level[:：]\s*(\d+(?:\.\d+)?)",
        ]

        for pattern in confidence_patterns:
            match = re.search(pattern, response)
            if match:
                score = float(match.group(1))
                return min(max(score, 1.0), 10.0)  # limit to 1-10 range

        # If no explicit confidence found, estimate based on content quality
        if "certain" in response.lower() or "sure" in response.lower():
            return 8.0
        elif "probably" in response.lower() or "likely" in response.lower():
            return 6.0
        elif "uncertain" in response.lower() or "not sure" in response.lower():
            return 4.0
        else:
            return 7.0  # default medium confidence

    def analyze_response_confidence(self, response: str, simulate: bool = True) -> Dict[str, Any]:
        """
        Analyze confidence metrics of the response

        Args:
            response: model response
            simulate: whether to use simulated data (when real logprobs are not available)

        Returns:
            Dict[str, Any]: confidence analysis results
        """
        if simulate:
            # Simulate confidence calculation (for testing)
            response_length = len(response.split())

            # Simulate token confidence
            token_confs = [
                float(np.random.uniform(0.5, 2.0)) for _ in range(max(response_length, 1))
            ]

            # Calculate group confidence
            group_confs = self.compute_group_confidence(token_confs)

            # Calculate trace confidence
            trace_conf = self.compute_trace_confidence(token_confs)

        else:
            # In actual cases, this should be calculated from model's logprobs
            # Due to current framework limitations, we use content-based heuristic methods
            token_confs = []
            group_confs = []
            trace_conf = 0.0

        # Extract user-expressed confidence
        user_confidence = self.extract_confidence_score(response)

        confidence_analysis = {
            "token_confidences": token_confs,
            "group_confidences": group_confs,
            "trace_confidence": trace_conf,
            "user_expressed_confidence": user_confidence,
            "confidence_summary": {
                "avg_token_conf": float(np.mean(token_confs)) if token_confs else 0.0,
                "avg_group_conf": float(np.mean(group_confs)) if group_confs else 0.0,
                "trace_conf": trace_conf,
                "user_conf": user_confidence
            }
        }

        return confidence_analysis

    def process_response(self, response: str) -> Dict[str, Any]:
        """
        Process model response, including DeepConf-specific confidence analysis

        Args:
            response (str): model response

        Returns:
            Dict[str, Any]: processed response with confidence analysis
        """


        # Extract reasoning steps
        reasoning_steps = self.extract_reasoning_steps(response)


        # Extract final answer
        final_answer = self.extract_final_answer(response)


        # Analyze confidence
        confidence_analysis = self.analyze_response_confidence(response)

        # Store confidence metrics for later use
        self._last_confidence_metrics = confidence_analysis

        # Judge answer quality based on confidence
        user_conf = confidence_analysis["user_expressed_confidence"]
        trace_conf = confidence_analysis["confidence_summary"]["trace_conf"]

        # Overall confidence score
        overall_confidence = (user_conf + trace_conf * 10) / 2 if trace_conf > 0 else user_conf

        logger.info(f"User expressed confidence: {user_conf}/10")
        logger.info(f"Trace confidence: {trace_conf}")
        logger.info(f"Overall confidence: {overall_confidence:.2f}/10")

        return {
            "full_response": response,
            "answer": final_answer,
            "has_reasoning": len(reasoning_steps) > 0,
            "reasoning": "\n".join(reasoning_steps) if reasoning_steps else response,
            "reasoning_steps": reasoning_steps,
            "confidence_analysis": confidence_analysis,
            "overall_confidence": overall_confidence,
            # Add metadata
            "metadata": {
                "strategy_details": {
                    "name": self.name,
                    "description": self.description,
                    "k_top_tokens": self.k_top_tokens,
                    "window_size": self.window_size,
                    "confidence_threshold": self.confidence_threshold
                },
                "confidence_metrics": confidence_analysis["confidence_summary"],
                "reasoning_quality": {
                    "step_count": len(reasoning_steps),
                    "has_final_answer": bool(final_answer),
                    "confidence_expressed": user_conf > 0
                }
            }
        }

    def should_accept_response(self, processed_response: Dict[str, Any]) -> bool:
        """
        Judge whether to accept response based on confidence

        Args:
            processed_response: processed response

        Returns:
            bool: whether to accept this response
        """
        overall_conf = processed_response.get("overall_confidence", 0)
        has_answer = bool(processed_response.get("answer", "").strip())
        has_reasoning = processed_response.get("has_reasoning", False)

        # DeepConf acceptance criteria
        confidence_ok = overall_conf >= (self.confidence_threshold * 10)
        structure_ok = has_answer and has_reasoning

        accept = confidence_ok and structure_ok

        logger.info(f"Response acceptance judgment: confidence={confidence_ok} structure={structure_ok} -> {accept}")

        return accept

    def get_confidence_summary(self) -> Dict[str, Any]:
        """
        Get confidence summary of the latest reasoning

        Returns:
            Dict[str, Any]: confidence summary
        """
        return self._last_confidence_metrics.get("confidence_summary", {})


    def generate_prompt_extract_answer(self, question: Dict, rule: str = "user_conf") -> Dict[str, Any]:
        """
        Generates a batch of responses and cumulatively evaluates the best response for each rule
        at each step of the batch (from 1 to batch_size).

        Args:
            question (Dict): A dictionary containing the question text and reference answer.
            rule (str): The primary confidence metric to use for the main result,
                        which is determined from the full batch. Defaults to "user_conf".
                        Options: "avg_token_conf", "avg_group_conf", "trace_conf", "user_conf".

        Returns:
            Dict[str, Any]: A dictionary containing the correctness flag and other details
                            for the primary rule's best answer from the *full batch*.
                            The 'extra_info' field contains a detailed breakdown of evaluations
                            at each cumulative batch size step.
        """
        valid_rules = ["avg_token_conf", "avg_group_conf", "trace_conf", "user_conf"]
        if rule not in valid_rules:
            raise ValueError(f"Invalid rule: '{rule}'. Must be one of {valid_rules}")

        prompt = self.generate_prompt(question["question"], question["id"])
        # prompt = f"{question["question"]} please solve it in English."
        batch_size = max(int(self.batch_size), 1)
        processed_responses: List[Dict[str, Any]] = []
        total_response_tokens = 0

        for _ in range(batch_size):
            try:
                response_text = generate_completion(prompt, model=self.model)
                total_response_tokens += self.token_counter.count_tokens(response_text)
                processed = self.process_response(response_text)
                processed_responses.append(processed)
            except Exception as e:
                logger.warning(f"Failed to generate/process a batch response: {e}")
                continue

        valid_responses = [p for p in processed_responses if p and isinstance(p, dict)]

        if not valid_responses:
            return {
                "is_correct": False,
                "model_answer": "",
                "reference_answer": question.get('answer', ''),
                "prompt_length": self.token_counter.count_tokens(prompt) * batch_size,
                "response_length": total_response_tokens,
                "llm_response": "",
                "reasoning": None,
                "extra_info": json.dumps({"error": "No valid responses in batch."})
            }

        # --- MODIFICATION START ---
        # We will now loop through the cumulative sizes of the response pool.

        def score_by_rule(p: Dict[str, Any], r: str) -> float:
            return float(p.get('confidence_analysis', {}).get('confidence_summary', {}).get(r, 0.0))

        # This dictionary will store the evaluations for each cumulative step.
        # Structure: {1: {rule1_eval, rule2_eval}, 2: {rule1_eval, rule2_eval}, ...}
        evaluations_by_cumulative_size: Dict[int, Dict[str, Any]] = {}

        # Outer loop: Iterate from 1 up to the number of valid responses generated.
        for cumulative_size in range(1, len(valid_responses) + 1):
            # Consider only the first 'cumulative_size' responses
            current_pool = valid_responses[:cumulative_size]

            evaluations_for_this_size: Dict[str, Dict[str, Any]] = {}

            # Inner loop: For the current pool, find the best for each rule.
            for r in valid_rules:
                # Find the best response object within the current pool for this rule
                best_response_for_rule = max(current_pool, key=lambda p: score_by_rule(p, r))

                # Run the full judge_strategy on this specific best response
                evaluation_details = self.judge_strategy(best_response_for_rule, question)
                evaluation_details.update({
                        'confidence':score_by_rule(best_response_for_rule, r)
                })     # 加入confidence 字段
                # Store the complete evaluation result for this size and rule
                evaluations_for_this_size[r] = evaluation_details

            # Add the collected evaluations for this pool size to the main dictionary
            evaluations_by_cumulative_size[cumulative_size] = evaluations_for_this_size

        # --- MODIFICATION END ---

        # The main result is still determined from the full set of valid responses
        num_valid_responses = len(valid_responses)
        full_batch_evaluations = evaluations_by_cumulative_size.get(num_valid_responses, {})

        # If for some reason there are no evaluations (e.g., only invalid responses)
        if not full_batch_evaluations:
            return {
                "is_correct": False, "model_answer": "", "reference_answer": question.get('answer', ''),
                "prompt_length": self.token_counter.count_tokens(prompt) * batch_size,
                "response_length": total_response_tokens, "llm_response": "", "reasoning": None,
                "extra_info": json.dumps({"error": "No evaluations could be performed from the valid responses."})
            }

        final_result = full_batch_evaluations.get(rule, {})

        # We need the raw response object for the primary rule from the full batch to populate top-level info
        primary_best_response_obj = max(valid_responses, key=lambda p: score_by_rule(p, rule))

        # Assemble the final response dictionary
        final_result.update({
            'prompt_length': self.token_counter.count_tokens(prompt) * batch_size,
            'response_length': total_response_tokens,
            'extra_info': json.dumps({
                'selected_rule': rule,
                'evaluations_by_cumulative_size': evaluations_by_cumulative_size
            }),
            'llm_response': primary_best_response_obj.get('full_response', ''),
            'reasoning': primary_best_response_obj.get('reasoning', None)
        })

        return final_result

