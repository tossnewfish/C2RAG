# strategies/entropy_optimized_few_shot.py
from ..base import BaseStrategy
from cot_confidence.database.vector_db import VectorDatabase  # 假设您的VectorDB实现


class EntropyOptimizedFewShot(BaseStrategy):
    """
    一个高效的Few-shot CoT策略，它从一个预先由步骤熵优化过的
    数据库中检索示例。
    """

    def __init__(self, vector_db: VectorDatabase, num_examples: int = 2):
        super().__init__(
            name="Entropy-Optimized Few-shot CoT",
            description="Uses highly compressed and efficient examples pruned by step entropy."
        )
        self.vector_db = vector_db
        self.num_examples = num_examples
        print("INFO: This strategy expects the VectorDB to contain 'compressed_cot' fields.")

    def generate_prompt(self, question: str) -> str:
        """
        生成包含熵优化示例的提示。
        """
        # 从VectorDB中检索相似问题
        # 假设DB返回的记录中包含 "question" 和 "compressed_cot" 字段
        examples = self.vector_db.get_similar_questions_with_compressed_cot(
            question, k=self.num_examples
        )

        prompt = "Solve the following math problem by thinking step-by-step. You can use [SKIP] to bypass trivial steps.\n\n"

        # 构建Few-shot示例
        for example in examples:
            # example 格式: {"question": "...", "compressed_cot": "...", "final_answer": "..."}
            prompt += f"Q: {example['question']}\n"
            prompt += f"A: <think>\n{example['compressed_cot']}\n</think>\n{example['final_answer']}\n\n"

        # 添加当前需要解决的问题
        prompt += f"Q: {question}\n"
        prompt += "A: <think>\n"  # 引导模型开始思考

        return prompt