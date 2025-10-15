"""
I/O helpers for reading/writing small JSON stores used across the project.

Provides:
- read_cot_store() -> dict
- save_cot_data(cot_data: dict, mode: str = 'update') -> None

Behavior:
- If mode == 'update': read existing JSON (if exists), update with cot_data (shallow dict update), and write back.
- If mode == 'overwrite': replace the file contents with cot_data.

Writes are atomic (write to temp file then rename).
"""
import json
import os
import tempfile
from typing import Dict, Any,List

from .config import get_config
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def _ensure_parent_dir(path: str):
    parent = Path(path).parent
    parent.mkdir(parents=True, exist_ok=True)


def read_cot_store(json_path:str='') -> Dict[str, Any]:
    """Read and return the JSON object stored at config.COT_JSON_PATH.

    Returns empty dict if file doesn't exist or can't be parsed.
    """
    cfg = get_config()
    path = cfg.COT_JSON_PATH if json_path == '' else json_path
    with open(path, "r") as f:
        return json.load(f)
    if not path:
        logger.warning("COT_JSON_PATH is not configured")
        return {}
    try:
        if not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            if isinstance(data, dict):
                return data
            else:
                logger.warning("COT JSON store not a dict, returning empty dict")
                return {}
    except Exception as e:
        logger.exception(f"Failed to read COT JSON store at {path}: {e}")
        return {}

def judge_cot_question(question_key:str,json_path:str='') -> bool:
    """Read and return the JSON object stored at config.COT_JSON_PATH.

    Returns empty dict if file doesn't exist or can't be parsed.
    """
    json_dict = read_cot_store(json_path)
    if question_key in json_dict.keys() and json_dict[question_key]!=[]:
        return True
    else:
        return False

def read_cot_question_value(question_key:str) -> List[Any]:
    """Read and return the JSON object stored at config.COT_JSON_PATH.

    Returns empty dict if file doesn't exist or can't be parsed.
    """
    json_dict = read_cot_store()
    if question_key in json_dict.keys():
        return json_dict[question_key]
    else:
        return []

def save_cot_data(cot_data: Dict[str, Any], mode: str = "update") -> None:
    """Save `cot_data` dict into the JSON file at config.COT_JSON_PATH.

    Args:
        cot_data: dict mapping keys to compressed CoT strings (e.g., {key: compressed_cot}).
        mode: 'update' (default) will merge into existing file; 'overwrite' will replace file.
    """
    if not isinstance(cot_data, dict):
        raise ValueError("cot_data must be a dict")
    cfg = get_config()
    path = cfg.COT_JSON_PATH
    if not path:
        raise RuntimeError("COT_JSON_PATH is not configured in config")

    try:
        _ensure_parent_dir(path)
        if mode == "update":
            existing = read_cot_store()
            existing.update(cot_data)
            to_write = existing
        elif mode == "overwrite":
            to_write = cot_data
        else:
            raise ValueError("mode must be 'update' or 'overwrite'")

        # atomic write: write to temp file then replace
        dirpath = os.path.dirname(path) or "."
        fd, tmp = tempfile.mkstemp(dir=dirpath, prefix=".tmp_cot_", text=True)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(to_write, fh, ensure_ascii=True, indent=4) # make sure math jax can read it
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
            logger.info(f"Saved COT data to {path} (mode={mode}, keys_added={len(cot_data)})")
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except Exception:
                    pass
    except Exception as e:
        logger.exception(f"Failed to save COT data to {path}: {e}")
        raise


if __name__ == "__main__":
    # Quick CLI for manual testing
    import argparse
    parser = argparse.ArgumentParser(description="Test saving COT data to config.COT_JSON_PATH")
    parser.add_argument("--key", type=str, required=True, help="Key to store")
    parser.add_argument("--value", type=str, required=True, help="Value (compressed cot) to store")
    parser.add_argument("--mode", choices=["update", "overwrite"], default="update")
    args = parser.parse_args()
    test = {args.key: args.value}
    save_cot_data(test, mode=args.mode)
    print(f"Wrote key {args.key} to {get_config().COT_JSON_PATH} (mode={args.mode})")

