"""
Helpers to query a remote Milvus-like retrieval service and normalize results.

Public functions:
- query_milvus(question, k, endpoint, embedding_mode, timeout) -> (results_list, raw_data)
- normalize_response(data) -> list
- deduplicate_results_by_question(results) -> unique_results

The module is intentionally minimal and dependency-free beyond `requests`.
"""
import json
import logging
from typing import Any, Dict, List, Tuple, Optional

import requests
from utils.config import get_config
logger = logging.getLogger(__name__)


def normalize_response(data: Any) -> List[Dict[str, Any]]:
    """Normalize different remote response shapes into a list of dicts.

    Accepts lists or dicts with common container keys like 'results', 'data', or 'items'.
    Returns an empty list on unexpected formats.
    """
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if isinstance(data.get("results"), list):
            return data.get("results")
        if isinstance(data.get("data"), list):
            return data.get("data")
        if isinstance(data.get("items"), list):
            return data.get("items")
    return []


def deduplicate_results_by_question(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate a list of candidate dicts by their `question` field.

    Keeps the first occurrence of each unique question (case-insensitive, stripped).
    If `question` is missing, falls back to stringified item as the deduplication key.
    """
    seen = set()
    unique = []
    for r in results:
        try:
            q = r.get("question") if isinstance(r, dict) else None
        except Exception:
            q = None

        q_norm = None
        if isinstance(q, str):
            q_norm = q.strip().lower()

        if q_norm:
            if q_norm in seen:
                continue
            seen.add(q_norm)
            unique.append(r)
        else:
            try:
                fallback = json.dumps(r, ensure_ascii=False)
            except Exception:
                fallback = str(r)
            if fallback in seen:
                continue
            seen.add(fallback)
            unique.append(r)

    return unique


def query_milvus(
    question: str,
    k: int,
    endpoint: str = "http://localhost:8802/search",
    embedding_mode: str = "bge-m3",
    timeout: int = 10,
) -> Tuple[List[Dict[str, Any]], Optional[Any]]:
    """Query the remote retrieval endpoint and return normalized results and raw JSON.

    Returns (results_list, raw_data). On network or parsing errors, raises a
    requests.RequestException or ValueError to let the caller handle it.
    """
    params = {
        "question": question,
        "k": k,
        "embedding_mode": embedding_mode,
    }
    logger.info(f"Requesting remote retrieval k={k} embedding_mode={embedding_mode} from {endpoint}")
    resp = requests.get(endpoint, params=params, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    results = normalize_response(data)
    # for index,result in enumerate(results):
    #     logger.info('The {} result is {}'.format(index+1,result))
    return results, data


def _extract_numeric_similarity(item: Dict[str, Any]) -> Optional[float]:
    """Try to extract a numeric similarity/distance score from a candidate.

    Returns a float when possible. Preference order: 'similarity' (higher better),
    'score', then 'distance' (lower better, will be negated to make larger=bettter).
    If none found, returns None.
    """
    if not isinstance(item, dict):
        return None
    # similarity or score: larger is better
    for key in ("similarity", "score"):
        if item.get(key) is not None:
            try:
                return float(item.get(key))
            except Exception:
                pass

    # distance: smaller is better -> convert to negative so sorting descending yields closest first
    if item.get("distance") is not None:
        try:
            return -float(item.get("distance"))
        except Exception:
            pass

    return None


def sort_results_by_similarity(results: List[Dict[str, Any]], prefer: str = "distance") -> List[Dict[str, Any]]:
    """Sort candidates by a numeric relevance metric.

    prefer: 'distance' (default) treats smaller distances as more relevant;
            'similarity' treats larger similarity values as more relevant.

    Returns a new list sorted most-relevant first. Candidates without numeric
    metrics are kept at the end in their original order.
    """
    scored = []
    rest = []
    for idx, item in enumerate(results):
        val = None
        if prefer == "similarity":
            # try to get similarity or score (higher better)
            if isinstance(item, dict) and item.get("similarity") is not None:
                try:
                    val = float(item.get("similarity"))
                except Exception:
                    val = None
            elif isinstance(item, dict) and item.get("score") is not None:
                try:
                    val = float(item.get("score"))
                except Exception:
                    val = None
            # no numeric -> will go to rest
        else:
            # prefer distance (smaller better)
            if isinstance(item, dict) and item.get("distance") is not None:
                try:
                    # negate so larger=better for sorting descending
                    val = float(item.get("distance"))
                except Exception:
                    val = None

        if val is None:
            rest.append((idx, item))
        else:
            scored.append((val, idx, item))

    # sort scored by val desc (most relevant first), tie-breaker by original index
    scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    sorted_items = [it for (_, _, it) in scored] + [it for (_, it) in rest]
    return sorted_items


def request_once_milvus(
    question: str,
    k: int,
    endpoint: str='',
    embedding_mode: str = "bge-m3",
    timeout: int = 10,
    prefer: str = "distance",
) -> Tuple[List[Dict[str, Any]], Optional[Any]]:
    """Query the remote retrieval endpoint and return sorted, deduplicated results and raw JSON.

    prefer: 'distance' (default) treats smaller distances as more relevant;
            'similarity' treats larger similarity values as more relevant.

    Returns (results_list, raw_data). On network or parsing errors, raises a
    requests.RequestException or ValueError to let the caller handle it.
    """
    config = get_config()
    endpoint = config.ENDPOINT if endpoint == '' else endpoint
    raw_results, raw_data = query_milvus(
        question=question,
        k=k,
        endpoint=endpoint,
        embedding_mode=embedding_mode,
        timeout=timeout,
    )
    if not raw_results:
        return [], raw_data

    sorted_results = sort_results_by_similarity(raw_results, prefer=prefer)
    for index,result in enumerate(sorted_results):
        logger.info('TTTTTThe {} result is {}'.format(index+1,result))

    unique_results = deduplicate_results_by_question(sorted_results)
    dealed_results = []
    for i, item in enumerate(unique_results):
        this_dict =  {
        "id": item.get("id") if isinstance(item, dict) else None,
        "question": item.get("question") if isinstance(item, dict) else None,
        "solution": item.get("solution") if isinstance(item, dict) else None,
        "score": item.get("score") if isinstance(item, dict) else None,
        "answer": item.get("answer") if isinstance(item, dict) else None,
        "distance": item.get("distance") if isinstance(item, dict) else None,
        }
        dealed_results.append(this_dict)
    return dealed_results"""
Helpers to query a remote Milvus-like retrieval service and normalize results.

Public functions:
- query_milvus(question, k, endpoint, embedding_mode, timeout) -> (results_list, raw_data)
- normalize_response(data) -> list
- deduplicate_results_by_question(results) -> unique_results

The module is intentionally minimal and dependency-free beyond `requests`.
"""
import json
import logging
from typing import Any, Dict, List, Tuple, Optional

import requests
from utils.config import get_config
logger = logging.getLogger(__name__)


def normalize_response(data: Any) -> List[Dict[str, Any]]:
    """Normalize different remote response shapes into a list of dicts.

    Accepts lists or dicts with common container keys like 'results', 'data', or 'items'.
    Returns an empty list on unexpected formats.
    """
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if isinstance(data.get("results"), list):
            return data.get("results")
        if isinstance(data.get("data"), list):
            return data.get("data")
        if isinstance(data.get("items"), list):
            return data.get("items")
    return []


def deduplicate_results_by_question(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate a list of candidate dicts by their `question` field.

    Keeps the first occurrence of each unique question (case-insensitive, stripped).
    If `question` is missing, falls back to stringified item as the deduplication key.
    """
    seen = set()
    unique = []
    for r in results:
        try:
            q = r.get("question") if isinstance(r, dict) else None
        except Exception:
            q = None

        q_norm = None
        if isinstance(q, str):
            q_norm = q.strip().lower()

        if q_norm:
            if q_norm in seen:
                continue
            seen.add(q_norm)
            unique.append(r)
        else:
            try:
                fallback = json.dumps(r, ensure_ascii=False)
            except Exception:
                fallback = str(r)
            if fallback in seen:
                continue
            seen.add(fallback)
            unique.append(r)

    return unique


def query_milvus(
    question: str,
    k: int,
    endpoint: str = "http://localhost:8802/search",
    embedding_mode: str = "bge-m3",
    timeout: int = 10,
) -> Tuple[List[Dict[str, Any]], Optional[Any]]:
    """Query the remote retrieval endpoint and return normalized results and raw JSON.

    Returns (results_list, raw_data). On network or parsing errors, raises a
    requests.RequestException or ValueError to let the caller handle it.
    """
    params = {
        "question": question,
        "k": k,
        "embedding_mode": embedding_mode,
    }
    logger.info(f"Requesting remote retrieval k={k} embedding_mode={embedding_mode} from {endpoint}")
    resp = requests.get(endpoint, params=params, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    results = normalize_response(data)
    # for index,result in enumerate(results):
    #     logger.info('The {} result is {}'.format(index+1,result))
    return results, data


def _extract_numeric_similarity(item: Dict[str, Any]) -> Optional[float]:
    """Try to extract a numeric similarity/distance score from a candidate.

    Returns a float when possible. Preference order: 'similarity' (higher better),
    'score', then 'distance' (lower better, will be negated to make larger=bettter).
    If none found, returns None.
    """
    if not isinstance(item, dict):
        return None
    # similarity or score: larger is better
    for key in ("similarity", "score"):
        if item.get(key) is not None:
            try:
                return float(item.get(key))
            except Exception:
                pass

    # distance: smaller is better -> convert to negative so sorting descending yields closest first
    if item.get("distance") is not None:
        try:
            return -float(item.get("distance"))
        except Exception:
            pass

    return None


def sort_results_by_similarity(results: List[Dict[str, Any]], prefer: str = "distance") -> List[Dict[str, Any]]:
    """Sort candidates by a numeric relevance metric.

    prefer: 'distance' (default) treats smaller distances as more relevant;
            'similarity' treats larger similarity values as more relevant.

    Returns a new list sorted most-relevant first. Candidates without numeric
    metrics are kept at the end in their original order.
    """
    scored = []
    rest = []
    for idx, item in enumerate(results):
        val = None
        if prefer == "similarity":
            # try to get similarity or score (higher better)
            if isinstance(item, dict) and item.get("similarity") is not None:
                try:
                    val = float(item.get("similarity"))
                except Exception:
                    val = None
            elif isinstance(item, dict) and item.get("score") is not None:
                try:
                    val = float(item.get("score"))
                except Exception:
                    val = None
            # no numeric -> will go to rest
        else:
            # prefer distance (smaller better)
            if isinstance(item, dict) and item.get("distance") is not None:
                try:
                    # negate so larger=better for sorting descending
                    val = float(item.get("distance"))
                except Exception:
                    val = None

        if val is None:
            rest.append((idx, item))
        else:
            scored.append((val, idx, item))

    # sort scored by val desc (most relevant first), tie-breaker by original index
    scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    sorted_items = [it for (_, _, it) in scored] + [it for (_, it) in rest]
    return sorted_items


def request_once_milvus(
    question: str,
    k: int,
    endpoint: str='',
    embedding_mode: str = "bge-m3",
    timeout: int = 10,
    prefer: str = "distance",
) -> Tuple[List[Dict[str, Any]], Optional[Any]]:
    """Query the remote retrieval endpoint and return sorted, deduplicated results and raw JSON.

    prefer: 'distance' (default) treats smaller distances as more relevant;
            'similarity' treats larger similarity values as more relevant.

    Returns (results_list, raw_data). On network or parsing errors, raises a
    requests.RequestException or ValueError to let the caller handle it.
    """
    config = get_config()
    endpoint = config.ENDPOINT if endpoint == '' else endpoint
    raw_results, raw_data = query_milvus(
        question=question,
        k=k,
        endpoint=endpoint,
        embedding_mode=embedding_mode,
        timeout=timeout,
    )
    if not raw_results:
        return [], raw_data

    sorted_results = sort_results_by_similarity(raw_results, prefer=prefer)
    for index,result in enumerate(sorted_results):
        logger.info('TTTTTThe {} result is {}'.format(index+1,result))

    unique_results = deduplicate_results_by_question(sorted_results)
    dealed_results = []
    for i, item in enumerate(unique_results):
        this_dict =  {
        "id": item.get("id") if isinstance(item, dict) else None,
        "question": item.get("question") if isinstance(item, dict) else None,
        "solution": item.get("solution") if isinstance(item, dict) else None,
        "score": item.get("score") if isinstance(item, dict) else None,
        "answer": item.get("answer") if isinstance(item, dict) else None,
        "distance": item.get("distance") if isinstance(item, dict) else None,
        }
        dealed_results.append(this_dict)
    return dealed_results