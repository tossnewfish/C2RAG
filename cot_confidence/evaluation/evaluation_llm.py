import time
from typing import Dict, Any, List, Tuple, Optional
from openai import OpenAI
import json
from cot_confidence.models import get_client

from utils.config import get_config



def evaluate_answer_by_llm(llm_response_answer: str, reference_answer: str) -> bool:
    """
    使用LLM来检验模型答案相对于参考答案是否正确。

    Args:
        llm_response_answer (str): 模型生成的答案字符串。
        reference_answer (str): 标准参考答案字符串。

    Returns:
        bool: 如果答案被LLM判定为正确，则返回True；否则返回False。
    """
    # 确保输入是字符串类型
    llm_response_answer = str(llm_response_answer)
    reference_answer = str(reference_answer)

    prompt_template = f"""
        You are a meticulous evaluator. Your task is to determine if the "Model's Answer" is factually and semantically correct compared to the "Reference Answer".

        - Ignore minor formatting differences, typos, or extra conversational text.
        - For numerical answers, they must be mathematically equal (e.g., "7.0" is equal to "7").
        - For text answers, they must mean the same thing (e.g., "The day will be Friday" is semantically equal to "Friday").

        Respond with only a JSON object containing a single key "is_correct" with a boolean value (true or false). Do not add any other text before or after the JSON.

        ---
        **Example 1:**
        Model's Answer: "The number is 4."
        Reference Answer: "4"
        Your Output:
        {{
          "is_correct": true
        }}
        ---
        **Example 2:**
        Model's Answer: "7."
        Reference Answer: "7"
        Your Output:
        {{
          "is_correct": true
        }}
        ---
        **Example 3:**
        Model's Answer: "The number of girls is 12"
        Reference Answer: "12"
        Your Output:
        {{
          "is_correct": true
        }}
        ---
        **Example 4:**
        Model's Answer: "5"
        Reference Answer: "7"
        Your Output:
        {{
          "is_correct": false
        }}
        ---
        **Example 5:**
        Model's Answer: "Thursday"
        Reference Answer: "Friday"
        Your Output:
        {{
          "is_correct": false
        }}
        ---
        **Evaluation Task:**
        Model's Answer: "{llm_response_answer}"
        Reference Answer: "{reference_answer}"
        Your Output:
    """
    config = get_config()

    _,evaluation_client = get_client(config.LLM_MODEL)
    try:
        # 建议为评估任务选择一个速度快、成本低的模型
        completion = evaluation_client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "user", "content": prompt_template}
            ],
            temperature=0.0,  # 评估是确定性任务，温度设为0
            response_format={"type": "json_object"}  # 开启JSON模式，确保输出稳定
        )

        llm_output = completion.choices[0].message.content
        data = json.loads(llm_output)
        is_correct = data.get("is_correct")

        if isinstance(is_correct, bool):
            return is_correct
        else:
            # 如果LLM返回了非布尔值，则视为评估失败
            return llm_response_answer==reference_answer

    except Exception as e:
        print(f"LLM evaluation result attempt failed: {e}")
    # 如果所有重试都失败，则默认返回False，这是一个安全的选择
    return False
