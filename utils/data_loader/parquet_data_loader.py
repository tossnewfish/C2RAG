"""
Parquet数据集加载模块，用于从Hugging Face加载Parquet格式的数据集
专门处理如HuggingFaceH4/aime_2024等数据集
"""

import os
import json
import logging
from typing import Dict, List, Any, Optional
from datasets import load_dataset, Dataset

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = "../src/data/hf_datasets"


def load_parquet_dataset(
        dataset_name: str,
        split: str = "train",
        max_samples: Optional[int] = None,
        cache_dir: Optional[str] = DEFAULT_CACHE_DIR,
        save_to_json: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    加载Parquet格式的数据集（如HuggingFaceH4/aime_2024），优先从本地加载

    Args:
        dataset_name (str): 数据集名称，如 "HuggingFaceH4/aime_2024"
        split (str): 数据集分割，默认为 "train"
        max_samples (Optional[int]): 最大样本数量
        cache_dir (Optional[str]): 数据集缓存目录
        save_to_json (Optional[str]): 保存转换后的数据集到JSON文件的路径

    Returns:
        List[Dict[str, Any]]: 格式化后的问题列表
    """
    questions = []
    # 如果用户指定了save_to_json，则使用该路径；否则，构建一个默认路径
    local_json_path = save_to_json or os.path.join(cache_dir or DEFAULT_CACHE_DIR,
                                                   f"{dataset_name.replace('/', '_')}_{split}.json")

    # 优先尝试本地加载
    if os.path.exists(local_json_path):
        logger.info(f"检测到本地已存在数据文件: {local_json_path}，优先加载本地数据")
        try:
            with open(local_json_path, 'r', encoding='utf-8') as f:
                questions = json.load(f)
            if max_samples and max_samples < len(questions):
                questions = questions[:max_samples]
            logger.info(f"已从本地加载 {len(questions)} 个问题")
            return questions
        except Exception as e:
            logger.warning(f"本地数据加载失败: {e}，将尝试从HuggingFace下载")
    try:
        logger.info(f"正在从Hugging Face加载Parquet数据集 {dataset_name}，分割: {split}")
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            logger.info(f"使用缓存目录: {cache_dir}")
        ds = load_dataset(dataset_name, split=split, cache_dir=cache_dir)
        if max_samples and max_samples < len(ds):
            ds = ds.select(range(max_samples))
        for i, item in enumerate(ds):
            problem = item.get("problem") or item.get("question") or item.get("input")
            answer = item.get("answer") or item.get("output") or item.get("target")
            if not problem or answer is None:
                logger.warning(f"跳过项 {i + 1}：未找到problem或answer")
                continue
            questions.append({
                "id": f"{dataset_name.replace('/', '_')}_{i + 1}",
                "question": problem.strip(),
                "answer": str(answer).strip()
            })
        # 保存到本地json
        if local_json_path:
            save_dir = os.path.dirname(local_json_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            with open(local_json_path, 'w', encoding='utf-8') as f:
                json.dump(questions, f, ensure_ascii=False, indent=2)
            logger.info(f"已将 {len(questions)} 个问题保存到 {local_json_path}")
        logger.info(f"已加载 {len(questions)} 个问题")
        return questions
    except Exception as e:
        logger.error(f"加载数据集 {dataset_name} 时出错: {e}")
        return []


def combine_parquet_datasets(
        dataset_names: List[str],
        max_samples_per_dataset: Optional[int] = None,
        cache_dir: Optional[str] = DEFAULT_CACHE_DIR,
        save_dir: Optional[str] = None,
        split: str = "train"
) -> List[Dict[str, Any]]:
    """
    组合多个Parquet格式的数据集

    Args:
        dataset_names (List[str]): 数据集名称列表
        max_samples_per_dataset (Optional[int]): 每个数据集的最大样本数量
        cache_dir (Optional[str]): 数据集缓存目录
        save_dir (Optional[str]): 保存转换后的各数据集到JSON文件的目录
        split (str): 数据集分割

    Returns:
        List[Dict[str, Any]]: 组合后的问题列表
    """
    combined_questions = []

    for dataset_name in dataset_names:
        # 构建保存JSON文件路径
        save_to_json = None
        if save_dir:
            # 将 'HuggingFaceH4/aime_2024' 转换为 'HuggingFaceH4_aime_2024.json'
            dataset_simple_name = dataset_name.replace('/', '_')
            save_to_json = os.path.join(save_dir, f"{dataset_simple_name}_{split}.json")

        # 加载单个数据集
        questions = load_parquet_dataset(
            dataset_name=dataset_name,
            split=split,
            max_samples=max_samples_per_dataset,
            cache_dir=cache_dir,
            save_to_json=save_to_json
        )

        combined_questions.extend(questions)
        logger.info(f"已添加 {len(questions)} 个问题 (来自 {dataset_name})")

    logger.info(f"总共组合了 {len(combined_questions)} 个问题")
    return combined_questions


# 示例用法
if __name__ == "__main__":
    # 在示例用法中，您可以更新为您需要的数据集列表
    datasets_to_combine = [
        "HuggingFaceH4/aime_2024",
        "MathArena/aime_2025",
        "MathArena/hmmt_feb_2025",
        "MathArena/brumo_2025"
    ]

    combined_questions = combine_parquet_datasets(
        dataset_names=datasets_to_combine,
        save_dir="../data/combined_parquet",  # 指定保存每个处理后数据集的目录
        split="train"
    )

    print(f"\n总共组合了 {len(combined_questions)} 个问题")
    if combined_questions:
        print("\n组合数据集的示例问题:")
        # 打印第一个问题
        print(json.dumps(combined_questions[0], ensure_ascii=False, indent=2))