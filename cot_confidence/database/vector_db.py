"""
Vector database interface for retrieving vectorized questions from a remote service.

This version removes local FAISS-based index and storage because the project will
rely entirely on a remote retrieval service. The class keeps a small set of
helper methods to purge any previously stored local DB artifacts and exposes the
remote retrieval + evaluation flow implemented in `remote_get_similar_chains`.
"""

import json
import logging
import re
from typing import Dict, List, Any
from cot_confidence.database import request_milvus
import requests
import time
from ..models import evaluate_response, generate_completion

# Configure logging in English
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class VectorDatabase:
    """Vector database shim that delegates to a remote retrieval service.

    Local FAISS/indexing functionality has been removed. This class intentionally
    avoids keeping a local in-memory index. It provides a helper to purge any
    leftover local files and the `remote_get_similar_chains` method for
    retrieving and evaluating examples from the remote service.
    """

    def __init__(self):
        pass


    # --- Remote retrieval + evaluation flow ---
    def remote_get_similar_chains(
        self,
        question: str,
        initial_k: int = 20,
        max_attempts: int = 5,
        selection_threshold: float = 8,
        expand_k: int = 20,
        request_timeout: int = 10,
        embedding_mode: str = "bge-m3",
    ) -> List[Dict[str, Any]]:
        """Query a remote retrieval service and evaluate each returned example.

        The remote service is expected to accept a GET request with query
        parameters `question` and `k` and return JSON. The returned JSON can be
        either a list of result objects or an object containing a `results`
        list. Each result object should ideally contain a solution/answer field
        (we will try a few common keys).

        For each retrieved example we call the project's `evaluate_response`
        (metric = 'example_helpfulness') to get a score (1-10) and explanation. If
        any example gets a score >= `selection_threshold` we select those and
        return them. If none meet the threshold, we retry up to `max_attempts`
        times requesting more neighbors (k increases by `expand_k` each try).

        If after all attempts no example meets the threshold, return the single
        best-scored example observed across all attempts.

        Returns a list of selected examples in descending score order. Each
        example dict contains at least: 'question', 'solution' (or 'answer'),
        'score', and 'explanation'.
        """
        attempt = 0
        current_k = initial_k

        best_overall = None
        selected_candidates: List[Dict[str, Any]] = []

        while attempt < max_attempts:
            time.sleep(3)
            attempt += 1
            try:
                # Include embedding_mode and keys in the request parameters.
                # keys are passed as a JSON-encoded list to be explicit for the remote service.
                logger.info(f"Requesting remote retrieval (attempt {attempt}) k={current_k} embedding_mode={embedding_mode}")
                results = request_milvus.request_once_milvus(
                        question=question,
                        k= current_k,
                        embedding_mode=embedding_mode)

                logger.info(f"Remote retrieval returned {len(results)} candidates")
                # logger.info('the type of result is {}'.format(type(results[0])))
                # if type(results[0]) == dict:
                #     print(results[0])
                # Evaluate each candidate
                for item in results:
                    time.sleep(3)
                    # Try common keys for solution/answer text
                    solution_text = "for the question {}, the solution is {}".format(item.get('question',''), item.get('solution',''))
                    # Use evaluate_response to score how helpful this solution is for the question
                    try:
                        eval_result = evaluate_response(question, "", solution_text, metric='example_helpfulness')
                        logger.info(f"Candidate evaluated: score={eval_result.get('score')}, explanation={eval_result.get('explanation', '')[:120]}")
                    except Exception as e:
                        logger.error(f"Evaluation failed for a candidate: {e}")
                        eval_result = {"score": 0, "explanation": f"Evaluation error: {e}"}
                    # Normalize/validate score
                    try:
                        score = float(eval_result.get('score', 0))
                    except Exception:
                        score = 0.0
                    # Clamp score to 1-10 where possible
                    if score < 1:
                        score = max(0.0, score)
                    candidate = {
                        'question': item.get('question') if isinstance(item, dict) else None,
                        'solution': solution_text,
                        'raw': item,
                        'score': score,
                        'answer': item.get('answer') if isinstance(item, dict) else None,
                        'explanation': eval_result.get('explanation', ''),
                        "distance": item.get("distance",0)
                    }

                    # Track best overall
                    if best_overall is None or candidate['score'] > best_overall['score']:
                        best_overall = candidate

                    # If candidate meets the threshold, collect it
                    if candidate['score'] >= selection_threshold:
                        selected_candidates.append(candidate)

                # If we found any candidates meeting threshold, return them sorted by score
                if selected_candidates:
                    selected_candidates.sort(key=lambda x: x['score'], reverse=True)
                    logger.info(f"Found {len(selected_candidates)} candidates meeting the threshold")
                    return selected_candidates

                # Otherwise, expand k and retry
                current_k += expand_k
                logger.info(f"No candidate met threshold; increasing k to {current_k} and retrying")
            except Exception as e:
                logger.error(f"Unexpected error during remote retrieval attempt {attempt}: {e}")
                current_k += expand_k

        # After all attempts, return the single best candidate observed (if any)
        if best_overall:
            logger.info(f"No candidate met threshold after {max_attempts} attempts; returning best overall with score {best_overall['score']}")
            return [best_overall]

        logger.info("No candidates found from remote retrieval")
        return []
