"""
Model interface for interacting with OpenAI-compatible APIs using a centralized
configuration and dynamic client management.
"""
import time
import logging
import re
import json
from typing import Dict, List, Any, Optional, Union

from openai import OpenAI, AsyncOpenAI
from utils.config import get_config
# from utils.logger.conversation_logger import ConversationLogger

# --- 1. Centralized Configuration ---
# Get the single configuration object instead of importing individual variables.


# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
# conv_logger = ConversationLogger()

# --- 2. Dynamic and Efficient Client Management ---
# Store clients in a dictionary to avoid creating redundant objects.
# The key is a tuple (api_key, base_url, is_async) to ensure one client per unique endpoint.
_clients: Dict[tuple, Union[OpenAI, AsyncOpenAI]] = {}


def get_client_(model_name: str, is_async: bool = False) -> Union[OpenAI, AsyncOpenAI]:
    """
    Dynamically gets or creates a client for a given model.
    This prevents creating duplicate clients for models using the same API endpoint.
    """
    config = get_config()
    # Determine which API key and base URL to use based on the model name
    if model_name == config.EVALUATION_MODEL:
        api_key = config.EVALUATION_API_KEY
        base_url = config.EVALUATION_API_BASE
    elif model_name == config.EMBEDDING_MODEL:
        api_key = config.EMBEDDING_API_KEY
        base_url = config.EMBEDDING_API_BASE
    elif model_name == config.REASONING_MODEL:
        api_key = config.REASONING_API_KEY
        base_url = config.REASONING_API_BASE
    elif model_name == config.EXTRACT_MODEL:
        api_key = config.EXTRACT_API_KEY
        base_url = config.EXTRACT_API_BASE
    else:  # Default to the main LLM client
        api_key = config.LLM_API_KEY
        base_url = config.LLM_API_BASE

    client_key = (api_key, base_url, is_async)
    if client_key not in _clients:
        logger.info(f"Creating new {'Async' if is_async else 'Sync'} client for base_url: {base_url}")
        ClientClass = AsyncOpenAI if is_async else OpenAI
        _clients[client_key] = ClientClass(api_key=api_key, base_url=base_url)

    return _clients[client_key]

def get_client(model_name: str, is_async: bool = False) -> Union[OpenAI, AsyncOpenAI]:
    """
    Dynamically gets or creates a client for a given model.
    This prevents creating duplicate clients for models using the same API endpoint.
    """
    config = get_config()
    # Determine which API key and base URL to use based on the model name
    api_key = config.LLM_API_KEY
    base_url = config.LLM_API_BASE
    client_key = (api_key, base_url, is_async)
    if client_key not in _clients:
        logger.info(f"Creating new {'Async' if is_async else 'Sync'} client for base_url: {base_url}")
        ClientClass = AsyncOpenAI if is_async else OpenAI
        _clients[client_key] = ClientClass(api_key=api_key, base_url=base_url)

    return config.LLM_MODEL, _clients[client_key]

PROMPT_EN_SUFFIX = "Please answer in English."

def _append_english_suffix(text: str) -> str:
    """Ensure every prompt ends with the English instruction."""
    if not text:
        return PROMPT_EN_SUFFIX
    stripped = text.strip()
    if PROMPT_EN_SUFFIX.lower() in stripped.lower():
        return text
    # Add a separating newline when appropriate
    sep = "\n\n" if not stripped.endswith((".", "!", "?")) else "\n"
    return f"{text}{sep}{PROMPT_EN_SUFFIX}"

def get_embedding(text: str, model: str ) -> List[float]:
    """
    Get text embedding vector

    Args:
        text (str): Input text
        model (str): Embedding model to use

    Returns:
        List[float]: Embedding vector
    """
    config = get_config()
    model = model or config.EMBEDDING_MODEL
    try:
        # Preprocess input text
        text = text.replace("\n", " ")

        logger.info(f"Getting text embedding using model: {model}")

        # Use embedding model specific client
        # Call OpenAI API to get embedding
        model, embedding_client = get_client(model)
        response = embedding_client.embeddings.create(
            model=model,
            input=text
        )

        # Return embedding vector
        return response.data[0].embedding
    except Exception as e:
        logger.error(f"Error getting embedding: {e}")
        # Log more detailed error information
        import traceback
        logger.error(f"Detailed error: {traceback.format_exc()}")
        raise

def generate_completion(
    prompt: Optional[str],
    model: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int =0,
    retry_count: int = 3,
    retry_delay: int = 5
) -> str:
    """
    Generate text completion

    Args:
        prompt (str): Input prompt
        model (str): Model to use
        temperature (float): Temperature parameter to control randomness
        max_tokens (int): Maximum tokens to generate
        retry_count (int): Number of retries
        retry_delay (int): Retry delay in seconds

    Returns:
        str: Generated text
    """
    config = get_config()
    max_tokens = config.MODEL_TOKEN if max_tokens == 0 else max_tokens
    for attempt in range(retry_count):
        try:
            start_time = time.time()

            logger.info(f"Generating text completion using model: {model}")

            # Select appropriate client based on model type
            model,client_to_use = get_client(model)
            # Ensure prompt carries the English instruction
            user_content = _append_english_suffix(prompt or "")

            # Call OpenAI API to generate completion (type ignore for client library typing)
            response = client_to_use.chat.completions.create(  # type: ignore
                model=model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": user_content}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )

            # Calculate elapsed time
            elapsed_time = time.time() - start_time
            logger.info(f"Completion generation took: {elapsed_time:.2f} seconds")

            # Return generated text
            return response.choices[0].message.content
        except Exception as e:
            logger.warning(f"Error generating completion (attempt {attempt+1}/{retry_count}): {e}")
            if attempt < retry_count - 1:
                time.sleep(retry_delay)
            else:
                logger.error(f"Failed to generate completion after maximum retries: {e}")
                # Log more detailed error information
                import traceback
                logger.error(f"Detailed error: {traceback.format_exc()}")
                raise


def return_generate_client(
        model: Optional[str] = None,
) -> tuple[str,AsyncOpenAI]:
    """
    Generate text completion

    Args:
        model (str): Model to use
    Returns:
        str: Generated text
    """
    model,async_client = get_client(model, is_async=True)
    return model, async_client


def clean_json_string1(text: str) -> str:
    """
    Clean JSON string, remove Markdown formatting and other content that may cause parsing errors

    Args:
        text (str): Original text

    Returns:
        str: Cleaned JSON string
    """
    # Remove possible Markdown JSON code blocks
    json_pattern = r'```(?:json)?\s*([\s\S]*?)\s*```'
    json_match = re.search(json_pattern, text)
    if json_match:
        return json_match.group(1).strip()

    # If no Markdown format matched, return original text with whitespace stripped
    return text.strip()
# python
def clean_json_string(text: str) -> str:
    """
    从模型返回文本中安全提取 JSON 字符串：
    - 优先提取 Markdown 中的 ```json ... ``` 块
    - 完整移除 `<think>...</think>` 块（含内部内容）
    - 尝试提取第一个外层大括号对象并验证为合法 JSON
    - 若无法提取，去除简单的标签并返回剩余文本的 strip 结果
    """
    if not text:
        return ""

    # 1) 优先处理 Markdown JSON 代码块
    json_block_pattern = r'```(?:json)?\s*([\s\S]*?)\s*```'
    m = re.search(json_block_pattern, text, re.IGNORECASE)
    if m:
        return m.group(1).strip()

    # 2) 完整移除 <think>...</think> 及其内容（忽略大小写）
    text = re.sub(r'<think[\s\S]*?<\/think>', '', text, flags=re.IGNORECASE)

    # 3) 尝试提取第一个外层大括号对象（尽可能匹配完整对象）
    obj_match = re.search(r'\{[\s\S]*\}', text)
    if obj_match:
        candidate = obj_match.group(0).strip()
        try:
            json.loads(candidate)
            return candidate
        except Exception:
            # 返回 candidate 供上层做进一步降级处理或日志记录
            return candidate

    # 4) 去掉剩余简单标签（仅标签本身），返回清理后的文本
    text_no_tags = re.sub(r'<\/?[\w\-]+>', '', text)
    return text_no_tags.strip()



def evaluate_response(
    question: str,
    reference_answer: str,
    model_response: str,
    metric: str = "accuracy",
        model: Optional[str] = None
) -> Dict[str, Any]:
    """
    Evaluate model response

    Args:
        question (str): Question
        reference_answer (str): Reference answer
        model_response (str): Model response
        metric (str): Evaluation metric
        model (str): Evaluation model to use

    Returns:
        Dict[str, Any]: Evaluation result
    """
    config = get_config()
    model = model or config.LLM_MODEL
    try:
        # Build evaluation prompt
        if metric == "accuracy":
            prompt = f"""
            Please strictly evaluate the accuracy of the following response:
            
            Question: {question}
            Reference answer: {reference_answer}
            Model response: {model_response}
            
            Please provide a strict binary score:
            - If the answer is completely correct (ignoring formatting errors), give 1 point
            - If the answer is wrong or incomplete, give 0 points

            
            Do not give scores between 0 and 1, must be 0 or 1.
            Return only JSON format: {{"score": score, "explanation": "explanation"}}
            
            Please answer in English.
            """
        elif metric == "reasoning_quality":
            prompt = f"""
            Please evaluate the reasoning quality of the following response:
            
            Question: {question}
            Model response: {model_response}
            
            Consider the clarity, logic, and reasonableness of the reasoning steps.
            Please provide a score (integer between 1-10, where 1 means very poor reasoning quality, 10 means excellent reasoning quality) and briefly explain the reason.
            Return only JSON format: {{"score": score, "explanation": "explanation"}}
            
            Please answer in English.
            """
        elif metric == "example_helpfulness":
            # New metric: how helpful is a retrieved example's solution for solving the target question
            # prompt = f"""
            # For the target question below, evaluate how helpful the following example solution is for solving the target question.
            #
            # Target question: {question}
            #
            # Retrieved example solution:
            # {model_response}
            #
            # Please rate how helpful the retrieved example solution is for solving the target question on a scale from 1 to 10 (1 = not helpful at all, 10 = extremely helpful). Provide a brief explanation for your score.
            #
            # Return only JSON format: {{"score": score, "explanation": "explanation"}}
            #
            # Please answer in English.
            # """
            prompt = """
           You are an expert mathematics teacher and AI specialist. Your task is to evaluate how helpful a retrieved mathematical problem and its solution (the context) is for solving a given target question.
            Please evaluate based on the following criteria:
            1.  **Consistency of Core Concepts and Theorems**: Do the context and the target question use the same mathematical theorems, formulas, or core concepts?
            2.  **Similarity of Problem-Solving Approach**: Can the steps and logic used to solve the context problem directly inspire or guide the solution for the target question?
            3.  **Presence of Misleading Information**: Does the context contain any irrelevant or misleading information that could confuse the problem-solving process?
            
            ---
            **[Target Question]**
            {{question}}
            
            ---
            **[Retrieved Context (Problem & Solution)]**
            {{model_response}}
            
            ---
            **[Evaluation]**
            Based on the criteria above, provide your detailed analysis and assign a score from 0 to 10. Output the result in JSON format.
            
            **Scoring Guide:**
            - **0**: **Harmful/Misleading.** The context contains incorrect information or a flawed approach that would actively hinder solving the target question.
            - **1-2**: **Completely Irrelevant.** The context has no connection to the target question's concepts, methods, or topic.
            - **3-4**: **Superficially Related.** The context shares keywords or a general topic (e.g., both are about geometry) but uses fundamentally different theorems or solution methods. It offers minimal to no help.
            - **5-6**: **Partially Helpful (Foundational).** The context covers a prerequisite concept or a foundational theorem that is necessary but not sufficient for solving the target question. It's a useful piece of the puzzle but doesn't show the full picture.
            - **7-8**: **Highly Helpful (Directly Applicable).** The context demonstrates a very similar problem-solving approach and utilizes the same core concepts or theorems. It provides strong guidance and insight.
            - **9-10**: **Extremely Helpful (Canonical Example).** The context is an almost identical problem type. Its solution can be used as a direct template or a perfect step-by-step guide for the target question. A score of **10** represents a textbook-perfect example.
            
            **Output Format:**
            {
              "analysis": "Your detailed analysis here...",
              "score": <an integer between 0 and 10>
            }
            """

        else:
            raise ValueError(f"Unsupported evaluation metric: {metric}")

        # Get evaluation result using evaluation model specific client
        response = generate_completion(prompt, model=model, temperature=0.3)
        
        # Log the evaluation interaction via conversation logger
        # try:
        #     conv_logger.log_conversation(
        #         question=question,
        #         model_response={
        #             "answer": model_response,
        #             "full_response": response,
        #             "has_reasoning": True,
        #             "reasoning": model_response
        #         },
        #         strategy_name=f"evaluation_{metric}",
        #         question_id=str(int(time.time())),
        #         reference_answer=reference_answer,
        #     )
        # except Exception as e:
        #     logger.warning(f"Failed to log evaluation conversation: {e}")

        # Clean and parse evaluation result
        try:
            cleaned_response = clean_json_string(response)
            logger.info(f"Cleaned JSON: {cleaned_response}")
            result = json.loads(cleaned_response)
            return result
        except json.JSONDecodeError:
            logger.error(f"Unable to parse evaluation result as JSON. Raw response: {response}")
            # Fallback: extract numeric score and explanation with regex
            try:
                score_match = re.search(r'"score"\s*:\s*([0-9.]+)', response)
                if score_match:
                    score = float(score_match.group(1))
                else:
                    # Try to find an integer between 1 and 10 in the response
                    alt_match = re.search(r'\b([1-9]|10)\b', response)
                    score = float(alt_match.group(1)) if alt_match else 0.0

                explanation_match = re.search(r'"explanation"\s*:\s*"([^"]+)"', response)
                explanation = explanation_match.group(1) if explanation_match else response.strip()
                return {"score": score, "explanation": explanation}
            except Exception as ex:
                logger.error(f"Error extracting score from evaluation response: {ex}")
                return {"score": 0, "explanation": "Unable to parse evaluation result"}
    except Exception as e:
        logger.error(f"Error evaluating response: {e}")
        import traceback
        logger.error(f"Detailed error: {traceback.format_exc()}")
        return {"score": 0, "explanation": f"Error in evaluation process: {e}"}


def generate_reasoning_chain(
    question: str,
    model: str,
    prompt_template: str = "You will be given a problem and use it to break it down into a series of logical reasoning traces. Only write down the reasoning process, do not answer the question yourself.\n\nQuestion: {question}\n\nPlease answer in English."
) -> str:
    """
    Generate reasoning chain for question

    Args:
        question (str): Question
        model (str): Model to use
        prompt_template (str): Prompt template

    Returns:
        str: Generated reasoning chain
    """
    config = get_config()
    model = model or config.REASONING_MODEL
    logger.info(f"Generating reasoning chain using model {model}")
    prompt = prompt_template.format(question=question)
    return generate_completion(prompt, model=model, temperature=0.3)
