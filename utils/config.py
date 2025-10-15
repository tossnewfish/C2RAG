"""
Configuration file for managing project configuration parameters using a class-based approach.
This structure improves organization, avoids global scope issues, and provides a single,
consistent way to access configuration values.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
from dotenv import load_dotenv
import logging
# Load environment variables from a .env file if it exists
load_dotenv()
logger = logging.getLogger(__name__)

class Config:
    """
    A centralized class to manage all configuration parameters for the project.
    It loads values from environment variables with sensible defaults and organizes
    them into logical attributes.
    """

    def __init__(self):
        # --- Basic Paths ---
        self.BASE_DIR: Path = Path(__file__).resolve().parent.parent
        self.VECTOR_DB_PATH: str = os.getenv("VECTOR_DB_PATH", str(self.BASE_DIR / "data" / "vector_store"))
        self.QUESTIONS_PATH: str = str(self.BASE_DIR / "data" / "questions.json")
        self.COT_JSON_PATH :str = os.getenv("COT_JSON_PATH",
                                                 str(self.BASE_DIR / "data" / "cot_examples.json"))
        self.RESULT_PATH: str = os.getenv("RESULT_PATH", str(self.BASE_DIR / "results"))
        self.RETRIEVE_JSON_PATH: str = os.getenv("RETRIEVE_JSON_PATH",
                                                 str(self.BASE_DIR / "data" / "retrieved_examples.json"))
        self.EVAL_RESULT_FILE: str = "eval_results.json"

        # --- General API Keys (used as defaults for other models) ---
        self.OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
        self.OPENAI_API_BASE: str = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
        self.DEEPSEEK_API_KEY: Optional[str] = os.getenv("DEEPSEEK_API_KEY")
        self.DEEPSEEK_API_BASE: str = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1")

        # --- Model Names ---
        self.LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4")
        self.EVALUATION_MODEL: str = os.getenv("EVALUATION_MODEL", "gpt-4")
        self.EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
        self.REASONING_MODEL: str = os.getenv("REASONING_MODEL", "deepseek-ai/DeepSeek-V3")
        self.EXTRACT_MODEL: str = os.getenv("EXTRACT_MODEL", "deepseek-ai/DeepSeek-V3")
        self.MODEL_MAX_TOKEN :int = os.getenv("MODEL_MAX_TOKEN",11000)
        self.EMBEDDING_MODEL_NAME:str = os.getenv("EMBEDDING_MODEL_NAME",'bge-m3')
        # --- Model-specific API Configurations ---
        # Each model can have its own key/base, falling back to the general ones.
        self.LLM_API_KEY: Optional[str] = os.getenv("LLM_API_KEY", self.OPENAI_API_KEY)
        self.LLM_API_BASE: str = os.getenv("LLM_API_BASE", self.OPENAI_API_BASE)

        self.EVALUATION_API_KEY: Optional[str] = os.getenv("EVALUATION_API_KEY", self.OPENAI_API_KEY)
        self.EVALUATION_API_BASE: str = os.getenv("EVALUATION_API_BASE", self.OPENAI_API_BASE)

        self.EMBEDDING_API_KEY: Optional[str] = os.getenv("EMBEDDING_API_KEY", self.OPENAI_API_KEY)
        self.EMBEDDING_API_BASE: str = os.getenv("EMBEDDING_API_BASE", self.OPENAI_API_BASE)

        self.REASONING_API_KEY: Optional[str] = os.getenv("REASONING_API_KEY", self.DEEPSEEK_API_KEY)
        self.REASONING_API_BASE: str = os.getenv("REASONING_API_BASE", self.DEEPSEEK_API_BASE)

        self.EXTRACT_API_KEY: Optional[str] = os.getenv("EXTRACT_API_KEY", self.DEEPSEEK_API_KEY)
        self.EXTRACT_API_BASE: str = os.getenv("EXTRACT_API_BASE", self.DEEPSEEK_API_BASE)

        # --- Endpoint & Other Settings ---
        self.ENDPOINT: str = os.getenv("ENDPOINT", "http://localhost:8000/search")
        self.MODEL_TOKEN: int = os.getenv("MODEL_MAX_TOKEN",self.MODEL_MAX_TOKEN)
        self.EMBEDDING_MODEL_NAME:str = os.getenv("EMBEDDING_MODEL_NAME",self.EMBEDDING_MODEL_NAME)
        
        # --- Nested Configurations ---
        # These are built by helper methods for better organization.
        self.COT_STRATEGIES: Dict[str, Any] = self._get_cot_strategies()
        self.EVALUATION_METRICS: Dict[str, Any] = self._get_evaluation_metrics()

    def update(self,
               llm_model: Optional[str] = None,
               llm_api_base: Optional[str] = None,
               llm_api_key: Optional[str] = None,
               embedding_model_name: Optional[str] = None):
        """
        Dynamically updates the configuration attributes.
        Only updates attributes that are explicitly provided.
        """
        if llm_model is not None:
            logger.info(f"Updating LLM_MODEL from '{self.LLM_MODEL}' to '{llm_model}'")
            self.LLM_MODEL = llm_model
        if llm_api_base is not None:
            logger.info(f"Updating LLM_API_BASE from '{self.LLM_API_BASE}' to '{llm_api_base}'")
            self.LLM_API_BASE = llm_api_base
        if llm_api_key is not None:
            logger.info("Updating LLM_API_KEY.")
            self.LLM_API_KEY = llm_api_key
        if embedding_model_name is not None:
            logger.info(f"Updating EMBEDDING_MODEL_NAME from '{self.EMBEDDING_MODEL_NAME}' to '{embedding_model_name}'")
            self.EMBEDDING_MODEL_NAME = embedding_model_name

    def _get_cot_strategies(self) -> Dict[str, Any]:
        """Builds and returns the CoT strategies dictionary."""
        return {
            "baseline": {"name": "Baseline (No CoT)",
                         "description": "Ask the model directly without adding any CoT prompts",
                         "model": self.LLM_MODEL},
            "zero_shot": {"name": "Zero-shot CoT",
                          "description": "Add 'Let's think step by step.' at the end of the prompt",
                          "prompt_suffix": "Let's think step by step.", "model": self.LLM_MODEL},
            "few_shot": {"name": "Few-shot CoT",
                         "description": "Use vector database to retrieve similar questions and their answers as examples",
                         "num_examples": 3, "model": self.LLM_MODEL},
            "auto_cot": {"name": "Auto-CoT",
                         "description": "Use vector database to retrieve similar questions and generate CoT reasoning process for them",
                         "num_examples": 3, "cot_prefix": "Let's think step by step.", "model": self.LLM_MODEL},
            "auto_reason": {"name": "AutoReason",
                            "description": "Use strong model to generate detailed reasoning chains",
                            "reasoning_prompt": "You will be given a problem and use it to break it down into a series of logical reasoning traces. Only write down the reasoning process, do not answer the question yourself. Please answer in English.",
                            "reasoning_model": self.REASONING_MODEL, "model": self.LLM_MODEL},
            "combined": {"name": "Auto-CoT + AutoReason",
                         "description": "Combine the advantages of Auto-CoT and AutoReason", "num_examples": 2,
                         "reasoning_model": self.REASONING_MODEL, "model": self.LLM_MODEL},
            "deepconf": {"name": "DeepConf", "description": "Confidence-based reasoning optimization strategy",
                         "k_top_tokens": 5, "window_size": 3, "confidence_threshold": 0.75, "max_reasoning_steps": 5,
                         "batch_size": int(os.getenv("DEEPCONF_BATCH_SIZE", "3")), "model": self.LLM_MODEL,"num_examples":3}
        }

    def _get_evaluation_metrics(self) -> Dict[str, Any]:
        """Builds and returns the evaluation metrics dictionary."""
        return {
            "accuracy": {"name": "Accuracy", "description": "Correctness rate of model responses", "weight": 0.4},
            "reasoning_quality": {"name": "Reasoning Quality",
                                  "description": "Evaluate the reasonableness and logic of model reasoning process",
                                  "weight": 0.3,
                                  "prompt": "Evaluate the reasoning quality of the following response. Consider the clarity, logic, and reasonableness of the reasoning steps. Rate from 1 to 10, where 1 means very poor reasoning quality and 10 means excellent reasoning quality. Please answer in English."},
            "robustness": {"name": "Robustness",
                           "description": "Performance consistency across different types of questions", "weight": 0.2},
            "efficiency": {"name": "Efficiency",
                           "description": "Time and computational resources required to generate answers",
                           "weight": 0.1}
        }


# --- Singleton Instance ---
# Create a single instance of the configuration that can be imported across the project.
_config_instance = Config()


def get_config() -> Config:
    """
    Returns a singleton configuration instance for the package.

    Use this accessor in other modules to ensure consistent configuration access.
    """
    return _config_instance


# --- ADDED: Global function to conveniently update the singleton instance ---
def update_config(llm_model: Optional[str] = None,
                  llm_api_base: Optional[str] = None,
                  llm_api_key: Optional[str] = None,
                  embedding_model_name: Optional[str] = None):
    """
    Public function to update the global configuration singleton.

    Args:
        llm_model (Optional[str]): The new name for the LLM model.
        llm_api_base (Optional[str]): The new base URL for the LLM API.
        llm_api_key (Optional[str]): The new API key for the LLM.
        embedding_model_name (Optional[str]): The new name for the embedding model.
    """
    _config_instance.update(
        llm_model=llm_model,
        llm_api_base=llm_api_base,
        llm_api_key=llm_api_key,
        embedding_model_name=embedding_model_name
    )