import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import asyncio
import aiofiles
from tqdm import tqdm
import os
import argparse
from openai import AsyncOpenAI
from math_verify import parse
from evaluate import load
from utils.config import get_config
import time

from utils.token_calculation import TikTokenCounter


def calculate_sentence_joint_entropy(tokens_list, logprobs_list, sentence_delimiter='ĊĊ'):

    if len(tokens_list) != len(logprobs_list):
        print("Error: tokens and logprobs length mismatch")
        return []

    sentences_data = []
    current_sentence_tokens = []
    current_sentence_logprobs_sum = 0.0 

    for i in range(len(tokens_list)):
        token = tokens_list[i]
        logprob = logprobs_list[i]

        current_sentence_tokens.append(token)
       
        current_sentence_logprobs_sum += logprob

        
        if sentence_delimiter in token:
            
            sentence_text = "".join(current_sentence_tokens) 
            
            joint_entropy = -current_sentence_logprobs_sum 
            
            sentences_data.append({
                'sentence': sentence_text.strip(),
                'joint_entropy': joint_entropy
            })
            
            
            current_sentence_tokens = []
            current_sentence_logprobs_sum = 0.0

    
    if current_sentence_tokens:
        sentence_text = "".join(current_sentence_tokens).strip()
        joint_entropy = -current_sentence_logprobs_sum
        sentences_data.append({
            'sentence': sentence_text,
            'joint_entropy': joint_entropy
        })
        
    return sentences_data

def calculate_average_token_entropy_per_sentence(tokens: list[str], token_entropies: list[float]) -> dict[str, float]:

    if len(tokens) != len(token_entropies):
        raise ValueError("tokens and token_entropies length mismatch")

    sentence_results = [] 
    current_sentence_tokens = []
    current_sentence_entropies = []

    for i, token in enumerate(tokens):
        
        if token == 'ĊĊ':
            
            if current_sentence_tokens:
                
                sentence_content = "".join(current_sentence_tokens) + token 
                
                if not current_sentence_entropies: 
                    avg_entropy = 0.0
                else:
                    avg_entropy = sum(current_sentence_entropies) / len(current_sentence_entropies)
                
                sentence_results.append((sentence_content.strip(), avg_entropy))
                
                current_sentence_tokens = []
                current_sentence_entropies = []
            else:
                
                sentence_results.append((token.strip(), 0.0))
                
        else:
            current_sentence_tokens.append(token)
            current_sentence_entropies.append(token_entropies[i])

  
    if current_sentence_tokens:
        sentence_content = "".join(current_sentence_tokens).strip()
        if not current_sentence_entropies:
            avg_entropy = 0.0
        else:
            avg_entropy = sum(current_sentence_entropies) / len(current_sentence_entropies)
        sentence_results.append((sentence_content, avg_entropy))

    
    result_dict = {}
    for content, entropy in sentence_results:
        result_dict[content] = entropy 
    
    return result_dict


def compute_neg_plogp(log_p_list):
    neg_plogp_list = []
    for log_p in log_p_list:
        p = math_old.exp(log_p)
        neg_plogp = -p * log_p
        neg_plogp_list.append(neg_plogp)
    return neg_plogp_list


import asyncio
import math as math_old  # Keep this for the exp function if needed elsewhere


# ---------------------------------------------------------------------------
# 新增的、更可靠的步骤熵计算函数
# ---------------------------------------------------------------------------
def calculate_step_entropy_from_logprobs(tokens: list[str], logprobs: list[float]) -> list[dict]:
    """
    Calculates the joint entropy for each reasoning step, where steps are delimited by double newlines.

    This function is more robust because it first identifies step boundaries in the full text
    and then maps tokens and logprobs to those steps, rather than relying on a specific
    tokenizer artifact like 'ĊĊ'.

    Args:
        tokens (list[str]): The list of tokens from the LLM's <think> block.
        logprobs (list[float]): The corresponding list of log probabilities for each token.

    Returns:
        list[dict]: A list of dictionaries, e.g., [{'index': 0, 'step': '...', 'score': ...}].
    """
    if not tokens:
        return []

    # 1. 将所有 token 拼接成完整的文本，然后按 `\n\n` 分割成步骤
    full_text = "".join(tokens)

    # Helper: robust splitting into steps
    def split_text_into_steps(text: str) -> list:
        """
        Split text into logical steps.

        Strategy:
        1) Prefer double-newline separators (authors often separate steps with blank lines).
        2) If double-newlines produce chunks, further split each chunk by sentence-ending punctuation (.!?),
           because authors may use single-newline between sentences; we do NOT treat colon ':' as a sentence terminator.
        3) After sentence splitting, merge any fragment that ends with a colon (or a label
           like 'Step 55:') with the following fragment, because a trailing ':' usually
           indicates that the content continues on the next line (e.g., "Which simplifies to:\n -x < 12").

        Returns a list of stripped, non-empty step strings.
        """
        # 1) Try double-newline split first
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        if not paragraphs:
            return [text.strip()] if text.strip() else []

        import re
        final_steps = []

        def split_paragraph_to_sentences(para: str) -> list:
            """
            Split paragraph into sentences or labeled blocks.

            Uses regex to split on either:
              - end-of-sentence punctuation followed by whitespace (?<=[.!?])\s+
              - OR a newline that is immediately followed by a 'Step' label: \n(?=\s*Step\s*\d+:)

            After splitting, merge any fragment that ends with ':' with the following fragment.
            """
            # Split on sentence boundaries or newline before 'Step <num>:'
            parts = re.split(r'(?<=[.!?])\s+|\n(?=\s*Step\s*\d+:)', para.strip())
            parts = [p.strip() for p in parts if p.strip()]

            # Merge colon-terminated fragments
            merged = []
            i = 0
            while i < len(parts):
                cur = parts[i]
                if cur.rstrip().endswith(':') and i + 1 < len(parts):
                    combined = (cur + ' ' + parts[i + 1]).strip()
                    merged.append(combined)
                    i += 2
                else:
                    merged.append(cur)
                    i += 1

            return merged

        for para in paragraphs:
            parts = split_paragraph_to_sentences(para)
            final_steps.extend(parts)

        return final_steps

    # 过滤掉空的步骤
    steps_text = split_text_into_steps(full_text)

    if not steps_text:
        # 如果分割后没有有效步骤（可能整个<think>块为空或只有空格）
        return [{'index': 0, 'step': full_text.strip(), 'score': -sum(logprobs)}]

    step_data = []
    token_cursor = 0  # 用于追踪当前处理到哪个 token

    # 2. 遍历分割好的文本步骤，并从原始 token 列表中找到对应的部分
    for step_index, target_step_text in enumerate(steps_text):
        current_step_logprobs = []
        reconstructed_text = ""

        # 从 token_cursor 开始，累加 token 直到它们组成当前的文本步骤
        start_token_index = token_cursor
        while token_cursor < len(tokens):
            token = tokens[token_cursor]
            reconstructed_text += token

            # 当累加的文本在去除首尾空格后与目标步骤文本相匹配时，我们找到了该步骤的所有 token
            if reconstructed_text.strip() == target_step_text:
                # 提取该步骤对应的所有 logprobs
                current_step_logprobs = logprobs[start_token_index: token_cursor + 1]
                token_cursor += 1  # 移动光标，为下一个步骤做准备
                break
            token_cursor += 1

        # 如果没有找到完全匹配（可能因为 tokenization 或 空白差异），尝试更宽松的匹配：
        if not current_step_logprobs:
            # 从 start_token_index 向前尝试累加直到与目标步骤文本在包含关系上匹配
            temp_cursor = start_token_index
            accumulated = ""
            matched = False
            while temp_cursor < len(tokens):
                accumulated += tokens[temp_cursor]
                if target_step_text in accumulated:
                    # we consider this a match
                    current_step_logprobs = logprobs[start_token_index: temp_cursor + 1]
                    token_cursor = temp_cursor + 1
                    matched = True
                    break
                temp_cursor += 1

            if not matched:
                # As a fallback, assign zero-score for this step to avoid crashing
                current_step_logprobs = []

        # 3. 计算该步骤的联合熵 (Joint Entropy)
        # 联合熵是衡量整个步骤信息量的直接指标，等于所有 logprobs 总和的负数。
        joint_entropy = -sum(current_step_logprobs) if current_step_logprobs else 0.0

        step_data.append({
            'index': step_index,
            'step': target_step_text,
            'score': joint_entropy  # 'score' 现在是该步骤的联合熵
        })

    return step_data


# ---------------------------------------------------------------------------
# 您原有的 `generate_single_answer` 函数，但内部调用了新的熵计算逻辑
# ---------------------------------------------------------------------------
async def llm_evaluate_cot(client, model,original_solution: str, generated_cot: str, question: str) -> bool:
    """
    Uses a multiple-choice prompt to force the LLM into a classification role.
    This is the most robust method to prevent the model from generating a CoT.
    """
    config = get_config()
    # try:
    #     original_think_block = original_solution.split('<think>')[1].split('</think>')[0].strip()
    # except IndexError:
    #     original_think_block = original_solution
    #
    # try:
    #     generated_think_block = generated_cot.split('<think>')[1].split('</think>')[0].strip()
    # except IndexError:
    #     generated_think_block = ""

    # if not generated_think_block:
    #     return False
    original_think_block = original_solution
    generated_think_block = generated_cot
    # --- NEW MULTIPLE-CHOICE PROMPT ---
    eval_prompt = f"""You are an AI assistant performing a quality check. Read the following math problem, the original step-by-step solution, and a generated summary. Based on whether the summary includes all critical steps from the original, choose one of the options below.

[Problem]
{question}

[Original Solution]
{original_think_block}

[Generated Summary]
{generated_think_block}

Which of the following best describes the "Generated Summary"?
(A) PASS: The summary correctly includes all critical steps and logical leaps from the original solution.
(B) FAIL: The summary has omitted one or more critical steps, formulas, or logical leaps found in the original solution.

Your answer must be a single letter: (A) or (B).
"""

    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": eval_prompt}],
            temperature=0.0,
            max_tokens=config.MODEL_TOKEN # Restrict output to a single letter and parenthesis
        )
        decision = response.choices[0].message.content.strip().upper()
        # print('The decision is ',decision)
        # print(f"--- Evaluator LLM Decision: '{decision}' ---")
        # Check if the response contains 'A'
        return "(A)" in decision or "A" in decision
    except Exception as e:
        print(f"Error during LLM evaluation: {e}")
        return False
async def generate_single_answer(client, question: str, solution: str, answers: str, model_name: str,
                                 token_calculator: TikTokenCounter) -> tuple[str, list[dict]]:
    """
    Generates and validates a CoT. If validation fails, it retries up to 3 times.
    If all attempts fail, it returns the original solution as a fallback.
    """
    max_generation_attempts = 3

    # The original full solution will be our fallback
    fallback_cot = solution  # The full original response
    # print('origin solution', solution)
    for attempt in range(max_generation_attempts):
        time.sleep(3) # 短暂等待，避免过快请求
        # print(f"\n--- Generation Attempt {attempt + 1} of {max_generation_attempts} ---")

        # Call your existing generation function (now refactored as a helper)
        response_content, step_entropy_list = await _generate_and_process_cot(
            client, question, solution, answers, model_name, token_calculator
        )

        if not response_content or not step_entropy_list:
            print("Generation failed to produce a valid CoT. Retrying...")
            continue  # Go to the next attempt
        # print('response_content',response_content)
        # === New Evaluation Step ===
        is_valid = await llm_evaluate_cot(client,model_name, solution, response_content, question)

        if is_valid:
            print(f"--- CoT validation successful on attempt {attempt + 1}. ---")
            return response_content, step_entropy_list
        else:
            print(f"--- CoT validation failed on attempt {attempt + 1}. Regenerating... ---")

    # If all attempts fail, return the original, full solution as a safe fallback
    print("\n--- All generation attempts failed validation. Returning original solution as fallback. ---")
    # We need to generate an entropy list for the fallback solution, or return an empty one
    # For simplicity, we'll return an empty list here.
    return fallback_cot, []


def ensure_think_tags(solution: str) -> str:
    solution = solution.strip()
    if not (solution.startswith('<think>') and '</think>' in solution):
        # 如果没有以<think>开头或</think>结尾，则加上
        return f"<think>{solution}</think>"
    return solution


async def _generate_and_process_cot(client, question: str, solution: str, answers: str, model_name: str,
                                    token_calculator: TikTokenCounter) -> tuple[str, list[dict]]:
    """
    This is your original generation logic, now refactored into a helper function.
    It performs a single attempt to generate and process a CoT.
    """
    config =get_config()
    max_retries = 2  # Retries for API errors or parsing errors
    last_error = None
    last_response_content = ""
    solution_ = ensure_think_tags(solution)

    cot_prompt = f"""
    The following is a math problem:

    [Math Problem]
    {question}
    [Solution]
    {solution_}
    [Answers]
    {answers}
    **Your Goal:**
    Extract the thinking process from the `[Solution]` text and reformat it.

    **Critical Instructions:**
    - **DO NOT** solve the problem yourself. The complete reasoning is already in the `[Solution]`.
    - **DO NOT** alter, summarize, add to, or omit any part of the original reasoning. Your job is purely to reformat the existing logical steps.
    - Preserve the original line of thinking exactly as it is presented.

    **Formatting Rules:**

    1.  Use double newlines to separate distinct logical steps or paragraphs from the original solution.
    2.  Convert all mathematical formulas and notations (e.g., √, ², ≥) into proper LaTeX, enclosed in `$ ... $` for inline math or `$$ ... $$` for display math.
    3.  Ensure all LaTeX commands use standard ASCII characters (e.g., use `\\sqrt`, not `√`; `\\infty`, not `∞`).
    4.  Verify that all backslashes `\\` within LaTeX are correctly escaped for a string.
    5.  Wrap the entire extracted thinking process in `<think>` and `</think>` tags.
    """

    for attempt in range(max_retries):
        time.sleep(3)
        try:
            response = await client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": cot_prompt}],
                max_tokens=config.MODEL_TOKEN,
                temperature=0,
                top_p=1,
                n=1,
                logprobs=True,
                top_logprobs=5
            )

            response_content = response.choices[0].message.content.strip()
            response_content = response_content.replace('\\', '\\\\')
            last_response_content = response_content

            if response.choices[0].logprobs:
                tokens = [lp.token for lp in response.choices[0].logprobs.content]
                logprobs = [lp.logprob for lp in response.choices[0].logprobs.content]

                if '<think>' in tokens and '</think>' in tokens:
                    start_index = tokens.index('<think>') + 1
                    end_index = tokens.index('</think>')
                    think_block_tokens = tokens[start_index:end_index]
                    think_block_logprobs = logprobs[start_index:end_index]
                else:
                    think_block_tokens = tokens
                    think_block_logprobs = logprobs
                step_entropy_list = calculate_step_entropy_from_logprobs(
                    think_block_tokens, think_block_logprobs
                )

                for step_dict in step_entropy_list:
                    step_dict['step'] = step_dict['step'].replace('\\', '\\\\')

                return response_content, step_entropy_list

        except Exception as e:
            last_error = e
            print(f"Inner generation/parsing attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                await asyncio.sleep(2)

    print(f"Inner generation function failed after {max_retries} retries. Last error: {last_error}")
    return last_response_content, []





async def generate_single_answer11(client, question: str, solution: str, answers: str, model_name: str,
                                 token_calculator: TikTokenCounter) -> tuple[str, list[dict]]:
    """
    Generate a single answer for a question using the language model.
    Retries up to 5 times if parsing the <think> tags fails.
    Returns a tuple of (answer_text, step_entropy_list).
    """
    max_retries = 5
    last_error = None
    last_response_content = ""

    cot_prompt = f"""
    The following is a math problem:

    [Math Problem]

    {question}
    [Solution]
    {solution}
    [Answers]
    {answers}
    Your task is to solve it step by step. 
    1.Please wrap your thinking process in <think> and </think> tags and use double newlines to separate steps.
    2. All mathematical formulas and notations must be enclosed in LaTeX delimiters, like `$ ... $` or `$$ ... $$`.
    3. The entire response, including text and formulas, must use only standard ASCII characters for LaTeX commands (e.g., use `\sqrt`, not `√`).
    4. Ensure all backslashes `\` within LaTeX are correctly formatted.
    5. The entire response must be encoded in UTF-8.
  """

    for attempt in range(max_retries):
        try:
            response = await client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "user", "content": cot_prompt}
                ],
                max_tokens=8192,
                temperature=0.4,
                top_p=0.95,
                n=1,
                logprobs=True,
                top_logprobs=5  # top_logprobs对于熵计算不是必需的，但保留也无妨
            )

            response_content = response.choices[0].message.content.strip()


            output_tokens = token_calculator.count_tokens(response_content)
            response_content = response_content.replace('\\', '\\\\')
            last_response_content = response_content

            if response.choices[0].logprobs:
                tokens = []
                logprobs = []
                for token_logprob_data in response.choices[0].logprobs.content:
                    tokens.append(token_logprob_data.token)
                    logprobs.append(token_logprob_data.logprob)

                # 定位 <think> 和 </think> 标签之间的内容
                start_index = tokens.index('<think>') + 1
                end_index = tokens.index('</think>')

                think_block_tokens = tokens[start_index:end_index]
                think_block_logprobs = logprobs[start_index:end_index]

                # --- 调用全新的、更可靠的熵计算函数 ---
                step_entropy_list = calculate_step_entropy_from_logprobs(
                    think_block_tokens,
                    think_block_logprobs
                )

                print(f"Success on attempt {attempt + 1}. Number of steps found: {len(step_entropy_list)}")

                # 如果解析成功，返回结果并退出函数。
                return response_content, step_entropy_list

        except Exception as e:
            last_error = e
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                print("Retrying in 2 seconds...")
                await asyncio.sleep(2)

    print("All retry attempts failed.")
    print(f"Last error encountered: {last_error}")
    print("Returning last received response content and an empty list.")
    return last_response_content, []

async def generate_single_answer1(client, question: str, solution: str, answers: str, model_name: str,
                                 token_calculator: TikTokenCounter) -> tuple[str, list[dict]]:
    """
    Generate a single answer for a question using the language model.
    Retries up to 3 times if parsing the <think> tags fails.
    Returns a tuple of (answer_text, step_entropy_list).
    """

    max_retries = 5
    last_error = None
    last_response_content = ""

    cot_prompt = f"""
    The following is a math problem:

    [Math Problem]

    {question}
    [Solution]
    {solution}
    [Answers]
    {answers}
    Your task is to solve it step by step. 
    Please wrap your thinking process in <think> and </think> tags.
    Please answer use LaTeX for all mathematical notations in English.
    """

    # Loop for a maximum of 3 attempts
    for attempt in range(max_retries):
        # print(f"--- Attempt {attempt + 1} of {max_retries} ---")
        try:
            response = await client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "user", "content": cot_prompt}
                ],
                max_tokens=8192,  # It's good practice to set a reasonable max_tokens limit
                temperature=0.6,
                top_p=0.95,
                n=1,
                logprobs=True,
                top_logprobs=5
            )

            response_content = response.choices[0].message.content.strip()
            last_response_content = response_content  # Save the last response in case all retries fail

            output_tokens = token_calculator.count_tokens(response_content)
            print('Output tokens:', output_tokens)

            if response.choices[0].logprobs:
                tokens = []
                logprobs = []
                for token_logprob_data in response.choices[0].logprobs.content:
                    tokens.append(token_logprob_data.token)
                    logprobs.append(token_logprob_data.logprob)

                # This block will now raise a ValueError if tags are not found,
                # which will be caught by the outer except block to trigger a retry.
                start_index = tokens.index('<think>') + 1
                end_index = tokens.index('</think>')

                tokens_example2 = tokens[start_index:end_index]
                logit_scores_example2 = logprobs[start_index:end_index]

                # --- All your calculations remain the same ---
                result = compute_neg_plogp(logit_scores_example2)
                ccc = calculate_average_token_entropy_per_sentence(tokens_example2, result)
                ccc1_joint = calculate_sentence_joint_entropy(tokens_example2, logit_scores_example2)

                new_tokens = [key for key, value in ccc.items()]
                new_tokens_h = [value for key, value in ccc.items()]

                new_tokens1 = [i['sentence'] for i in ccc1_joint]
                new_tokens_h1 = [i['joint_entropy'] for i in ccc1_joint]

                dict1 = [{'index': i, 'step': new_tokens[i], 'score': new_tokens_h[i]} for i in range(len(new_tokens))]

                print(f"Success on attempt {attempt + 1}. Number of steps found: {len(dict1)}")

                # If parsing is successful, return the result and exit the function.
                return response_content, dict1

        except Exception as e:
            last_error = e
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                print("Retrying in 2 seconds...")
                await asyncio.sleep(2)  # Wait for 2 seconds before the next attempt

    # This code is only reached if all attempts in the loop fail
    print("All retry attempts failed.")
    print(f"Last error encountered: {last_error}")
    print("Returning last received response content and an empty list.")
    return last_response_content, []



async def evaluate_single_problem(
    prob: dict,
    client: AsyncOpenAI,
    model_name: str,
    tokenizer_path: str,
    sem: asyncio.Semaphore
) -> dict:
    async with sem:
        try:
            # print("Evaluating problem: {}".format(prob["question"]))
            
            math = load("competition_math") 
            
            # Generate single answer
            answer, step_entropy_dict1 = await generate_single_answer(client, prob["question"], model_name, tokenizer_path)
            if answer is None:
                return None
            
            # Extract answer and check correctness
            extracted_ans = parse(answer)
            if isinstance(extracted_ans, list):
                extracted_ans = str(extracted_ans[-1])  
            else:
                extracted_ans = str(extracted_ans)

            print('Extracted answer:', extracted_ans)

            pass_at_1 = 1 if math.compute(references=[str(prob["expected_answer"])], predictions=[extracted_ans])["accuracy"] > 0.99 else 0
            
            print("------------------------------------------------------------")
            print("Question:", prob["question"])
            print("Expected answer:", prob["expected_answer"])
            print("Generated answer:", answer)
            print("Pass@1:", pass_at_1)
            
            result = {
                "question": prob["question"],
                "expected_answer": prob["expected_answer"],
                "generated_answer": answer,
                "pass@1": pass_at_1,
                "step_entropy_dict1": step_entropy_dict1
            }
            return result
        except Exception as e:
            print(f"Error in evaluate_single_problem: {str(e)}")
            return None


async def save_results_async(output_file: str, data: dict):
    async with aiofiles.open(output_file, 'a') as f:
        await f.write(json.dumps(data) + '\n')


async def main(
    dataset_path: str,
    model_name: str, 
    tokenizer_path: str,
    base_url: str,
    api_key: str,
    output_file: str,
    debug: bool = False, 
    resume: bool = False,
    max_concurrent: int = 30
):
    # Initialize the AsyncOpenAI client
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key
    )
    
    # Load problems from dataset
    problems = []
    
    # Handle different dataset formats
    if dataset_path.endswith('.json'):
        with open(dataset_path, 'r') as f:
            problem = json.load(f)
            for i in problem:
                problems.append({
                    'question': i['problem'],
                    'expected_answer': i['answer']
                })
    elif dataset_path.endswith('.jsonl'):
        with open(dataset_path, 'r') as f:
            for line in f:
                problem = json.loads(line)
                problems.append({
                    'question': problem['question'],
                    'expected_answer': problem['answer']
                })
    else:
        raise ValueError("Dataset file must be either .json or .jsonl format")
        
    # If debug flag is active, only evaluate the first 50 problems
    if debug:
        problems = problems[:50]
        print("DEBUG MODE: processing only the first 50 problems.")

    # If resume flag is active, skip already evaluated problems
    if resume:
        if os.path.exists(output_file):
            # Deduplicate the results file
            dedup = {}
            with open(output_file, 'r') as res_file:
                for line in res_file:
                    if line.strip():
                        try:
                            rec = json.loads(line)
                            question = rec.get("question")
                            if question is not None:
                                dedup[question] = rec
                        except Exception as e:
                            continue

            # Write deduplicated results back to the file
            with open(output_file, 'w') as res_file:
                for rec in dedup.values():
                    res_file.write(json.dumps(rec) + "\n")

            evaluated_questions = set(dedup.keys())
            original_count = len(problems)
            problems = [p for p in problems if p["question"] not in evaluated_questions]
            skipped = original_count - len(problems)
            print(f"Resuming evaluation: Skipping {skipped} already evaluated problems.")
        else:
            print("No previous evaluation results found. Starting from scratch.")

    # Create a semaphore to limit concurrent tasks
    sem = asyncio.Semaphore(max_concurrent)
    
    # Create tasks for each problem
    tasks = [
        asyncio.create_task(evaluate_single_problem(prob, client, model_name, tokenizer_path, sem))
        for prob in problems
    ]
    
    results = []
    # Use as_completed to update progress with tqdm
    for future in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc='Processing problems'):
        result = await future
        # print('result',result)
        if result is not None:
            print("------------------------------------------------------------")
            results.append(result)
            # Save result immediately
            await save_results_async(output_file, result)

    if results:
        total_pass_at_1 = sum(result["pass@1"] for result in results)
        pass_at_1_rate = total_pass_at_1 / len(results) * 100
        print(f"\nFinal Pass@1 Rate: {pass_at_1_rate:.2f}%")

    print(f"Evaluation complete. Processed {len(results)} problems successfully.")
    


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Math problem evaluation script")
    
    # Model configuration
    parser.add_argument("--model_name", type=str, default="DeepSeek-R1-Distill-Qwen-7B", 
                       help="Model name to use for evaluation")
    parser.add_argument("--tokenizer_path", type=str, default="/root/DeepSeek-R1-Distill-Qwen-7B",
                       help="Path to tokenizer")
    parser.add_argument("--base_url", type=str, default="http://localhost:8019/v1",
                       help="Base URL for the API")
    parser.add_argument("--api_key", type=str, default="token-abc123",
                       help="API key for authentication")
    
    # Dataset configuration
    parser.add_argument("--dataset_path", type=str, default="/root/think_ada/dataset/deepscaler.json",
                       help="Path to the dataset file (.json or .jsonl)")
    parser.add_argument("--output_file", type=str, default="inference_complete_thinking_cot_deepscaler.jsonl",
                       help="Output file path for results")
    
    # Execution options
    parser.add_argument("--debug", action="store_true", default=False,
                       help="Run in debug mode (only evaluate the first 50 problems)")
    parser.add_argument("--resume", action="store_true", default=False,
                       help="Resume evaluation by skipping already evaluated problems")
    parser.add_argument("--max_concurrent", type=int, default=30,
                       help="Maximum number of concurrent requests")
    
    args = parser.parse_args()
    
    asyncio.run(main(
        dataset_path=args.dataset_path,
        model_name=args.model_name,
        tokenizer_path=args.tokenizer_path,
        base_url=args.base_url,
        api_key=args.api_key,
        output_file=args.output_file,
        debug=args.debug,
        resume=args.resume,
        max_concurrent=args.max_concurrent
    ))
