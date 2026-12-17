from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from time import sleep

from app.config import get_settings


@dataclass
class GenerationConfig:
    model_provider: str = "openai"
    model_name: str = "gpt-4.1-mini"
    temperature: float = 0.7
    max_tokens: int = 500
    timeout_seconds: int = 30
    retry_count: int = 0
    provider_api_key: Optional[str] = None
    azure_openai_endpoint: Optional[str] = None
    azure_openai_api_version: Optional[str] = None


class ProviderConfigurationError(RuntimeError):
    pass


class BaseTargetSystem:
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        raise NotImplementedError

    def _with_retries(self, operation):
        attempts = self.config.retry_count + 1
        last_error = None
        for attempt in range(attempts):
            try:
                return operation()
            except Exception as exc:
                last_error = exc
                if attempt < attempts - 1:
                    sleep(min(2**attempt, 4) * 0.25)
        raise last_error


class OpenAITargetSystem(BaseTargetSystem):
    def __init__(self, config: GenerationConfig) -> None:
        settings = get_settings()
        api_key = config.provider_api_key or settings.openai_api_key
        if not api_key:
            raise ProviderConfigurationError("OpenAI API key is required. Enter it in the UI or set OPENAI_API_KEY.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ProviderConfigurationError("Install the openai package to use model_provider=openai.") from exc
        self.config = config
        self.client = OpenAI(api_key=api_key, timeout=config.timeout_seconds)

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        def call_api():
            input_text = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
            return self.client.responses.create(
                model=self.config.model_name,
                input=input_text,
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_tokens,
            )

        response = self._with_retries(call_api)
        return getattr(response, "output_text", "") or str(response)


class AnthropicTargetSystem(BaseTargetSystem):
    def __init__(self, config: GenerationConfig) -> None:
        settings = get_settings()
        api_key = config.provider_api_key or settings.anthropic_api_key
        if not api_key:
            raise ProviderConfigurationError("Anthropic API key is required. Enter it in the UI or set ANTHROPIC_API_KEY.")
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ProviderConfigurationError("Install the anthropic package to use model_provider=anthropic.") from exc
        self.config = config
        self.client = Anthropic(api_key=api_key, timeout=config.timeout_seconds)

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        def call_api():
            return self.client.messages.create(
                model=self.config.model_name,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                system=system_prompt or "",
                messages=[{"role": "user", "content": prompt}],
            )

        message = self._with_retries(call_api)
        return "".join(getattr(block, "text", "") for block in message.content).strip()


class AzureOpenAITargetSystem(BaseTargetSystem):
    def __init__(self, config: GenerationConfig) -> None:
        settings = get_settings()
        api_key = config.provider_api_key or settings.openai_api_key
        azure_endpoint = config.azure_openai_endpoint or settings.azure_openai_endpoint
        api_version = config.azure_openai_api_version or settings.azure_openai_api_version
        if not api_key or not azure_endpoint:
            raise ProviderConfigurationError(
                "Azure OpenAI API key and endpoint are required. Enter them in the UI or set OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT."
            )
        try:
            from openai import AzureOpenAI
        except ImportError as exc:
            raise ProviderConfigurationError("Install the openai package to use model_provider=azure_openai.") from exc
        self.config = config
        self.client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
            timeout=config.timeout_seconds,
        )

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        def call_api():
            input_text = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
            return self.client.responses.create(
                model=self.config.model_name,
                input=input_text,
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_tokens,
            )

        response = self._with_retries(call_api)
        return getattr(response, "output_text", "") or str(response)


class GeminiTargetSystem(BaseTargetSystem):
    def __init__(self, config: GenerationConfig) -> None:
        settings = get_settings()
        api_key = config.provider_api_key or settings.gemini_api_key
        if not api_key:
            raise ProviderConfigurationError("Gemini API key is required. Enter it in the UI or set GEMINI_API_KEY.")
        try:
            from google import genai
        except ImportError as exc:
            raise ProviderConfigurationError("Install the google-genai package to use model_provider=gemini.") from exc
        self.config = config
        self.client = genai.Client(api_key=api_key)

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        def call_api():
            input_text = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
            return self.client.models.generate_content(
                model=self.config.model_name,
                contents=input_text,
                config={
                    "temperature": self.config.temperature,
                    "max_output_tokens": self.config.max_tokens,
                },
            )

        response = self._with_retries(call_api)
        return getattr(response, "text", "") or str(response)


def build_target_system(config: GenerationConfig) -> BaseTargetSystem:
    if config.model_provider == "openai":
        return OpenAITargetSystem(config)
    if config.model_provider == "anthropic":
        return AnthropicTargetSystem(config)
    if config.model_provider == "azure_openai":
        return AzureOpenAITargetSystem(config)
    if config.model_provider == "gemini":
        return GeminiTargetSystem(config)
    raise ProviderConfigurationError(f"Unsupported model provider: {config.model_provider}")
