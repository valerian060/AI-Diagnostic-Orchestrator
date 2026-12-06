from __future__ import annotations

from typing import Any, AsyncIterator, List, Optional, Type

import httpx
from google.genai.errors import APIError
from langchain_core.messages import AIMessageChunk
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from logging_config import log_event
from settings import settings


def status_code(error: Exception) -> Optional[int]:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code

    status = getattr(error, "code", None)
    if status is None:
        status = getattr(error, "status_code", None)
    try:
        return int(status) # type: ignore
    except (TypeError, ValueError):
        return None


def fallback_action(error: Exception) -> Optional[str]:
    status = status_code(error)
    if status in {401, 403, 429}:
        return "key"
    if status is not None and 500 <= status <= 599:
        return "model"
    if isinstance(error, (httpx.TimeoutException, httpx.ConnectError)):
        return "model"
    return None


class GeminiLLM:
    """Gemini chat model with key rotation and ordered model fallback."""

    def __init__(
        self,
        models: Optional[List[str]] = None,
        api_keys: Optional[List[str]] = None,
        output_schema: Optional[Type[BaseModel]] = None,
    ) -> None:
        self.models = models or settings.gemini_llm_models
        self.api_keys: List[Optional[str]] = api_keys or settings.gemini_api_keys or [None] # type: ignore
        self.output_schema = output_schema
        if not self.models:
            raise ValueError("At least one Gemini chat model must be configured.")
        self._runnables: dict[tuple[str, Optional[str]], Any] = {}

    def with_structured_output(self, schema: Type[BaseModel]) -> GeminiLLM:
        return GeminiLLM(self.models, self.api_keys, output_schema=schema) # type: ignore

    def _create_model(self, model_name: str, api_key: Optional[str]) -> Any:
        kwargs: dict[str, Any] = {
            "model": model_name,
            "temperature": 0.0,
        }
        if api_key:
            kwargs["api_key"] = api_key
        model = ChatGoogleGenerativeAI(**kwargs)
        if self.output_schema is not None:
            return model.with_structured_output(self.output_schema)
        return model

    def _get_runnable(self, model_name: str, api_key: Optional[str]) -> Any:
        candidate = (model_name, api_key)
        if candidate not in self._runnables:
            self._runnables[candidate] = self._create_model(model_name, api_key)
        return self._runnables[candidate]

    async def ainvoke(self, input: Any, **kwargs: Any) -> Any:
        last_error: Optional[Exception] = None

        for model_name in self.models:
            for api_key in self.api_keys:
                try:
                    return await self._get_runnable(model_name, api_key).ainvoke(
                        input, **kwargs
                    )
                except (APIError, httpx.HTTPError) as exc:
                    action = fallback_action(exc)
                    if action is None:
                        raise

                    last_error = exc
                    log_event(
                        "gemini_fallback",
                        source="llm_loader",
                        model=model_name,
                        fallback=action,
                        status_code=status_code(exc),
                    )
                    if action == "model":
                        break

        if last_error is not None:
            raise last_error
        raise RuntimeError("No Gemini chat model attempts were made.")

    async def astream(self, input: Any, **kwargs: Any) -> AsyncIterator[AIMessageChunk]:
        last_error: Optional[Exception] = None

        for model_name in self.models:
            for api_key in self.api_keys:
                emitted_chunk = False
                try:
                    async for chunk in self._get_runnable(model_name, api_key).astream(
                        input, **kwargs
                    ):
                        emitted_chunk = True
                        yield chunk
                    return
                except (APIError, httpx.HTTPError) as exc:
                    if emitted_chunk:
                        log_event(
                            "gemini_stream_interrupted",
                            source="llm_loader",
                            model=model_name,
                            status_code=status_code(exc),
                        )
                        raise

                    action = fallback_action(exc)
                    if action is None:
                        raise

                    last_error = exc
                    log_event(
                        "gemini_fallback",
                        source="llm_loader",
                        model=model_name,
                        fallback=action,
                        status_code=status_code(exc),
                    )
                    if action == "model":
                        break

        if last_error is not None:
            raise last_error
        raise RuntimeError("No Gemini chat model attempts were made.")


def load_llm() -> GeminiLLM:
    return GeminiLLM()
