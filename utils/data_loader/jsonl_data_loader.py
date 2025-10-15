"""
JSONL数据集加载模块，用于从Hugging Face加载JSONL格式的数据集
专门处理nvidia/AceReason-Math等数据集
"""

import os
import json
import logging
from typing import Dict, List, Any, Optional
from pathlib import Path
from datasets import load_dataset, Dataset

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 定义默认的数据集缓存目录
DEFAULT_CACHE_DIR = "../src/data/hf_datasets"

def load_jsonl_dataset(
    dataset_name: str,
    split: str = "train",
    max_samples: Optional[int] = None,
    cache_dir: Optional[str] = DEFAULT_CACHE_DIR,
    local_jsonl_path: Optional[str] = None,
    save_to_json: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    加载JSONL格式的数据集（如nvidia/AceReason-Math）

    Args:
        dataset_name (str): 数据集名称，如 "nvidia/AceReason-Math"
        split (str): 数据集分割，默认为 "train"
        max_samples (Optional[int]): 最大样本数量，如果为None则加载全部
        cache_dir (Optional[str]): 数据集缓存目录
        local_jsonl_path (Optional[str]): 本地JSONL文件路径，如果提供则从本地加载
        save_to_json (Optional[str]): 保存转换后的数据集到JSON文件的路径

    Returns:
        List[Dict[str, Any]]: 格式化后的问题列表
    """
    questions = []

    try:
        # 如果提供了本地JSONL文件路径，则从本地加载
        if local_jsonl_path and os.path.exists(local_jsonl_path):
            logger.info(f"从本地JSONL文件 {local_jsonl_path} 加载数据集")
            questions = load_from_local_jsonl(local_jsonl_path, max_samples)
            logger.info(f"已从本地JSONL文件加载 {len(questions)} 个问题")
            return questions

        # 否则，从Hugging Face加载
        logger.info(f"正在从Hugging Face加载数据集 {dataset_name}，分割: {split}")

        # 创建缓存目录
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            logger.info(f"使用缓存目录: {cache_dir}")

        # 加载数据集
        ds = load_dataset(dataset_name, split=split, cache_dir=cache_dir)

        # 如果指定了最大样本数量，则进行截断
        if max_samples and max_samples < len(ds):
            ds = ds.select(range(max_samples))

        # 将数据集转换为问题列表格式
        questions = convert_jsonl_dataset_to_questions(ds, dataset_name)

        # 如果指定了保存路径，则保存到本地JSON文件
        if save_to_json:
            save_dir = os.path.dirname(save_to_json)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)

            with open(save_to_json, 'w', encoding='utf-8') as f:
                json.dump(questions, f, ensure_ascii=False, indent=2)

            logger.info(f"已将 {len(questions)} 个问题保存到 {save_to_json}")

        logger.info(f"已加载 {len(questions)} 个问题")
        return questions

    except Exception as e:
        logger.error(f"加载数据集 {dataset_name} 时出错: {e}")
        return []

def load_from_local_jsonl(file_path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    从本地JSONL文件加载数据

    Args:
        file_path (str): JSONL文件路径
        max_samples (Optional[int]): 最大样本数量

    Returns:
        List[Dict[str, Any]]: 格式化后的问题列表
    """
    questions = []

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break

                line = line.strip()
                if not line:
                    continue

                try:
                    item = json.loads(line)
                    question = convert_jsonl_item_to_question(item, i + 1)
                    if question:
                        questions.append(question)
                except json.JSONDecodeError as e:
                    logger.warning(f"跳过第 {i+1} 行，JSON解析错误: {e}")
                    continue

    except Exception as e:
        logger.error(f"读取JSONL文件 {file_path} 时出错: {e}")

    return questions

def convert_jsonl_dataset_to_questions(ds: Dataset, dataset_name: str) -> List[Dict[str, Any]]:
    """
    将JSONL格式的数据集转换为问题列表格式

    Args:
        ds (Dataset): Hugging Face数据集
        dataset_name (str): 数据集名称

    Returns:
        List[Dict[str, Any]]: 格式化后的问题列表
    """
    questions = []

    # 根据数据集名称确定前缀
    if "nvidia" in dataset_name.lower() and "aceReason" in dataset_name:
        prefix = "aceReason"
        category = "math"
    elif "math" in dataset_name.lower():
        prefix = "math"
        category = "math"
    else:
        prefix = "question"
        category = "general"

    for i, item in enumerate(ds):
        question = convert_jsonl_item_to_question(item, i + 1, prefix, category)
        if question:
            questions.append(question)

    logger.info(f"已将数据集 {dataset_name} 转换为 {len(questions)} 个问题")
    return questions

def convert_jsonl_item_to_question(
    item: Dict[str, Any],
    index: int,
    prefix: str = "question",
    default_category: str = "general"
) -> Optional[Dict[str, Any]]:
    """
    将单个JSONL项目转换为问题格式

    Args:
        item (Dict[str, Any]): JSONL中的单个数据项
        index (int): 项目索引
        prefix (str): ID前缀
        default_category (str): 默认分类

    Returns:
        Optional[Dict[str, Any]]: 格式化后的问题，如果转换失败则返回None
    """
    try:
        # 提取问题文本
        question_text = None
        if "problem" in item:
            question_text = item["problem"]
        elif "question" in item:
            question_text = item["question"]
        elif "input" in item:
            question_text = item["input"]
        elif "text" in item:
            question_text = item["text"]

        # 提取答案
        answer = None
        if "answer" in item:
            answer = str(item["answer"])
        elif "output" in item:
            answer = str(item["output"])
        elif "target" in item:
            answer = str(item["target"])
        elif "label" in item:
            answer = str(item["label"])

        # solution 字段
        solution = None
        if "solution" in item:
            solution = item["solution"]

        # 如果没有找到问题或答案，返回None
        if not question_text or answer is None:
            logger.warning(f"跳过项 {index}：未找到问题或答案")
            return None

        # 生成问题ID
        question_id = f"{prefix}_{index}"
        if "id" in item:
            question_id = f"{prefix}_{item['id']}"

        # 提取分类
        category = default_category
        if "category" in item:
            category = item["Algebra"]

        level = None
        if "level" in item:
            question_type = item["level"]

        return {
            "id": question_id,
            "question": question_text.strip(),

            "answer": answer.strip(),
            "category": category,
            "solution": solution.strip() if solution else None
        }

    except Exception as e:
        logger.error(f"转换项 {index} 时出错: {e}")
        return None

def combine_jsonl_datasets(
    dataset_names: List[str],
    max_samples_per_dataset: Optional[int] = None,
    cache_dir: Optional[str] = DEFAULT_CACHE_DIR,
    local_jsonl_dir: Optional[str] = None,
    save_dir: Optional[str] = None,
    split: str = "train"
) -> List[Dict[str, Any]]:
    """
    组合多个JSONL格式的数据集

    Args:
        dataset_names (List[str]): 数据集名称列表
        max_samples_per_dataset (Optional[int]): 每个数据集的最大样本数量
        cache_dir (Optional[str]): 数据集缓存目录
        local_jsonl_dir (Optional[str]): 本地JSONL文件目录
        save_dir (Optional[str]): 保存转换后的数据集到JSON文件的目录
        split (str): 数据集分割

    Returns:
        List[Dict[str, Any]]: 组合后的问题列表
    """
    combined_questions = []

    for dataset_name in dataset_names:
        # 构建本地JSONL文件路径
        local_jsonl_path = None
        if local_jsonl_dir:
            dataset_simple_name = dataset_name.split("/")[-1]
            local_jsonl_path = os.path.join(local_jsonl_dir, f"{dataset_simple_name}.jsonl")

        # 构建保存JSON文件路径
        save_to_json = None
        if save_dir:
            dataset_simple_name = dataset_name.split("/")[-1]
            save_to_json = os.path.join(save_dir, f"{dataset_simple_name}.json")

        # 加载数据集
        questions = load_jsonl_dataset(
            dataset_name,
            split=split,
            max_samples=max_samples_per_dataset,
            cache_dir=cache_dir,
            local_jsonl_path=local_jsonl_path,
            save_to_json=save_to_json
        )

        combined_questions.extend(questions)
        logger.info(f"已添加 {len(questions)} 个问题 (来自 {dataset_name})")

    logger.info(f"总共组合了 {len(combined_questions)} 个问题")
    return combined_questions

# 示例使用方法
if __name__ == "__main__":
    # 加载nvidia/AceReason-Math数据集
    questions = load_jsonl_dataset(
        dataset_name="nvidia/AceReason-Math",
        split="train",
        max_samples=100,
        save_to_json="data/aceReason_math_sample.json"
    )

    print(f"加载了 {len(questions)} 个问题")
    if questions:
        print("示例问题:")
        print(json.dumps(questions[0], ensure_ascii=False, indent=2))

