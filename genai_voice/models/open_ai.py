"""LLM - llm.py"""
from typing import Optional
import os
from openai import (
    OpenAI,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
)

from genai_voice.config.defaults import Config
from genai_voice.logger.log_utils import LogLevels, log
from genai_voice.models.model_config import ModelGenerationConfig
from genai_voice.defintions.model_response_formats import ModelResponseFormat


class CustomOpenAIModel:
    """LLM"""

    def __init__(
        self,
        api_key: str,
        organization: Optional[str] = Config.OPENAI_ORG_ID,
        project: Optional[str] = Config.OPENAI_PROJECT_ID,
        model_name_and_version: str = Config.MODEL_GPT_TURBO_NAME,
        response_format: ModelResponseFormat = ModelResponseFormat.TEXT,
        model_seed: int = 0,
        log_level: LogLevels = LogLevels.ON,
    ) -> None:
        self.log_level = log_level
        self.model_name_and_version = model_name_and_version
        self.model_config = ModelGenerationConfig()
        self.model_config.generation["temperature"] = Config.TEMPERATURE
        self.model_config.generation["top_p"] = Config.TOP_P
        self.model_config.generation["top_k"] = Config.TOP_K
        self.model_config.generation["max_output_tokens"] = Config.MAX_OUTPUT_TOKENS
        self.model_config.generation["seed"] = model_seed
        self.model_config.generation["response_format"] = {
            "type": (
                "text" if response_format == ModelResponseFormat.TEXT else "json_object"
            )
        }
        log("Creating the OpenAI Model Client.")
        try:
            self.client = OpenAI(
                api_key=Config.GEMINI_API_KEY,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                timeout=15.0,
                max_retries=0
            )
            self.model_name_and_version = Config.GEMINI_MODEL_NAME
            log(f"Initialized OpenAI model: {self.model_name_and_version}", log_level)
        except Exception as e:
            log(f"Failed to initialize Gemini client: {type(e).__name__}", LogLevels.ON)
            raise

    @property
    def config(self) -> ModelGenerationConfig:
        """Config property"""
        return self.model_config

    @property
    def model_name(self) -> str:
        """Model name property"""
        return self.model_name_and_version

    def build_prompt(self, prompt: str, context: str) -> dict:
        """Build prompt for LLM"""
        prompt_template = {}
        if self.model_name.startswith(("gpt", "gemini")):
            prompt_template = {
                "role": "system",
                "content": f""" \
                            "{prompt}"
                            "{context}"
                            """,
            }
        else:
            log("This module supports only OpenAI GPT Models. Returning empty template.")
        return prompt_template

    def generate(self, messages: list, config: Optional[ModelGenerationConfig]):
        """Send the message to the model to get a response"""
        if not messages:
            raise ValueError("Messages are empty.")
        if not config:
            config = self.model_config
        gen_cfg = config.generation
        response = self.client.chat.completions.create(
            model=self.model_name_and_version,
            messages=messages,
            temperature=gen_cfg["temperature"],
            top_p=gen_cfg["top_p"],
            max_tokens=gen_cfg["max_output_tokens"],
        )
        content = response.choices[0].message.content if response.choices else None
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Model returned no response text.")
        return content

    def _candidate_models(self):
        """Return primary model followed by configured alternatives."""
        fallbacks = os.getenv(
            "GEMINI_FALLBACK_MODELS",
            "gemini-3.1-flash-lite,gemini-2.5-flash-lite"
        )

        models = [self.model_name_and_version]
        models.extend(
            model.strip()
            for model in fallbacks.split(",")
            if model.strip()
        )

        return list(dict.fromkeys(models))[:3]

    @staticmethod
    def _can_fallback(exc):
        """Only switch models for eligible provider failures."""
        if isinstance(exc, (APIConnectionError, APITimeoutError)):
            return True

        if isinstance(exc, APIStatusError):
            return exc.status_code in (
                404, 408, 429, 500, 502, 503, 504
            )

        return False

    def generate_stream(
        self,
        messages: list,
        config: Optional[ModelGenerationConfig]
    ):
        """Stream from primary model or a verified fallback."""
        if not messages:
            raise ValueError("Messages are empty.")

        config = config or self.model_config
        gen_cfg = config.generation
        models = self._candidate_models()

        for index, model in enumerate(models):
            emitted = False

            try:
                with self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=gen_cfg["temperature"],
                    top_p=gen_cfg["top_p"],
                    max_tokens=gen_cfg["max_output_tokens"],
                    stream=True
                ) as stream:

                    for chunk in stream:
                        if not chunk.choices:
                            continue

                        content = chunk.choices[0].delta.content

                        if content:
                            emitted = True
                            yield content

                if emitted:
                    return

                log(
                    f"Empty response from {model}",
                    LogLevels.ON
                )

                # Do not bypass an intentional empty response.
                raise RuntimeError("Model returned no response text")

            except Exception as exc:
                log(
                    f"Model {model} failed: "
                    f"{type(exc).__name__}",
                    LogLevels.ON
                )

                if emitted:
                    # Never mix two models' streamed responses.
                    raise

                if not self._can_fallback(exc):
                    raise

                if index == len(models) - 1:
                    raise

                log(
                    f"Switching to fallback: {models[index + 1]}",
                    LogLevels.ON
                )
