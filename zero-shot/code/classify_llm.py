"""
LLM-based classifier for harassment and doxing content.

Connects to a vLLM OpenAI-compatible endpoint and returns structured
JSON classifications for each post. Uses guided JSON decoding so the
model is constrained to the output schema at the token level.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, ValidationError, field_validator

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"
SYSTEM_PROMPT = (PROMPTS_DIR / "system_prompt.txt").read_text()

LABEL_VALUES = ("negative", "positive")
CONFIDENCE_VALUES = ("low", "medium", "high")

# JSON schema passed to vLLM guided_json for constrained decoding.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": list(LABEL_VALUES)},
        "confidence": {"type": "string", "enum": list(CONFIDENCE_VALUES)},
        "reasoning": {"type": "string", "maxLength": 500},
    },
    "required": ["label", "confidence", "reasoning"],
    "additionalProperties": False,
}

class HarmAnnotation(BaseModel):
    model_config = {"extra": "forbid"}

    reason: str
    text: str
    annotation_type: list[str]

class SpanAnnotationResponse(BaseModel):
    model_config = {"extra": "forbid"}

    annotations: list[HarmAnnotation]


class ClassificationResult(BaseModel):
    label: str
    confidence: str
    reasoning: str

    @field_validator("label")
    @classmethod
    def validate_label(cls, v: str) -> str:
        if v not in LABEL_VALUES:
            raise ValueError(f"label must be one of {LABEL_VALUES}, got {v!r}")
        return v

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: str) -> str:
        if v not in CONFIDENCE_VALUES:
            raise ValueError(f"confidence must be one of {CONFIDENCE_VALUES}, got {v!r}")
        return v


def _build_user_message(post: dict[str, Any]) -> str:
    thread_title = post.get("thread_title", "")
    author = post.get("author", "unknown")
    content = post.get("content", "")
    previous_posts = post.get("previous_posts") or []

    parts = []
    if thread_title:
        parts.append(f"[Thread: {thread_title}]")
    parts.append(f"[Author: {author}]")
    if previous_posts:
        parts.append("Previous posts in the thread:")
        for prev in previous_posts:
            prev_author = prev.get("author", "unknown")
            prev_content = prev.get("content", "")
            parts.append(f"[Previous Author: {prev_author}] {prev_content}")
        parts.append("Current post:")
    parts.append(content)
    return "\n".join(parts)


def _parse_response(raw: str) -> ClassificationResult:
    """Parse and validate the model's JSON response."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Model returned non-JSON: {raw[:200]!r}") from e
    try:
        return ClassificationResult(**data)
    except (ValidationError, TypeError) as e:
        raise ValueError(f"Schema validation failed: {e}") from e


class LLMClassifier:
    """
    Classifies posts by sending them to a vLLM endpoint.

    Parameters
    ----------
    base_url:
        OpenAI-compatible API root (e.g. http://localhost:8000/v1).
    model:
        Model name as registered in vLLM (e.g. Qwen/Qwen3-30B-A3B).
    max_retries:
        Number of times to retry a failed request before giving up.
    retry_delay:
        Seconds to wait between retries.
    thinking_budget:
        Token budget for Qwen3 thinking mode (0 disables thinking).
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        thinking_budget: int = 0,
    ) -> None:
        self.base_url = base_url or os.environ.get(
            "VLLM_BASE_URL", "http://localhost:8000/v1"
        )
        self.model = model or os.environ.get(
            "VLLM_MODEL", "Qwen/Qwen3.5-27B"
        )
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.thinking_budget = thinking_budget

        self._client = OpenAI(
            base_url=self.base_url,
            api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
        )

    def classify_post(self, post: dict[str, Any]) -> ClassificationResult:
        """
        Classify a single post.

        Raises ValueError if the model returns unparseable output after
        all retries are exhausted.
        """
        user_message = _build_user_message(post)

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                raw = self._complete(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_message},
                    ],
                    RESPONSE_SCHEMA,
                    300,
                )
                return _parse_response(raw)
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    logger.warning(
                        "classify attempt %d/%d failed for message_id=%s: %s",
                        attempt,
                        self.max_retries,
                        post.get("message_id"),
                        e,
                    )
                    time.sleep(self.retry_delay)

        raise ValueError(
            f"All {self.max_retries} attempts failed for message_id={post.get('message_id')}: {last_error}"
        )

    def classify_batch(
        self, posts: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Classify a list of posts, returning enriched records.

        Each returned record is the original post dict merged with the
        classification fields: label, confidence, reasoning, llm_error.
        Posts that fail all retries get label="error" for downstream triage.
        """
        results = []
        for post in posts:
            # previous_posts is only used to build the prompt; do not retain it
            # in the returned output schema.
            record = {k: v for k, v in post.items() if k != "previous_posts"}
            try:
                result = self.classify_post(post)
                record["label"] = result.label
                record["confidence"] = result.confidence
                record["reasoning"] = result.reasoning
                record["llm_error"] = None
            except ValueError as e:
                logger.error("Failed to classify message_id=%s: %s", post.get("message_id"), e)
                record["label"] = "error"
                record["confidence"] = "low"
                record["reasoning"] = ""
                record["llm_error"] = str(e)
            results.append(record)
        return results

    def _complete(self, messages, schema, max_tokens: int) -> str:
        response = self._request_completion(messages, schema, max_tokens)
        return response.choices[0].message.content or ""

    def _request_completion(self, messages, schema, max_tokens: int, *, span_mode=False):
        if span_mode and os.environ.get("VLLM_MODERN_SPAN_API") == "1":
            extra_body = {"structured_outputs": {"json": schema}}
            if os.environ.get("SPAN_THINKING") == "1":
                extra_body["chat_template_kwargs"] = {"enable_thinking": True}
            elif self.model.startswith(("Qwen3.5-", "Qwen3.6-")):
                extra_body["chat_template_kwargs"] = {"enable_thinking": False}
            max_tokens = int(max_tokens) #int(os.environ.get("SPAN_MAX_TOKENS", max_tokens))
        else:
            extra_body = {
                "guided_json": schema,
                "chat_template_kwargs": {
                    "enable_thinking": self.thinking_budget > 0,
                },
            }

        return self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.0,
            max_tokens=max_tokens,
            extra_body=extra_body,
        )

    def annotate_spans(
        self, content: str, template: str, categories: str, allowed_categories: set[str]
    ) -> dict:
        values = {"categories": categories, "text": content}
        prompt = re.sub(
            r"\{(categories|text)\}",
            lambda match: values[match[1]],
            template,
        )
        error = None
        diagnostics = {}
        raw = None

        max_tokens = int(os.environ.get("SPAN_MAX_TOKENS", "2048"))
        retry_ceiling = int(os.environ.get("SPAN_RETRY_MAX_TOKENS", str(max_tokens)))
        context_limit = int(os.environ.get("MAX_MODEL_LEN", "8192"))

        for attempt in range(self.max_retries):
            raw = None
            response = None
            diagnostics = {"finish_reason": None, "completion_tokens": None, "reasoning_present": None}
            try:
                response = self._request_completion(
                    [{"role": "user", "content": prompt}],
                    SpanAnnotationResponse.model_json_schema(),
                    max_tokens,
                    span_mode=True,
                )
                choice = response.choices[0]
                message = choice.message
                raw = message.content or ""
                diagnostics = {
                    "finish_reason": getattr(choice, "finish_reason", None),
                    "completion_tokens": getattr(getattr(response, "usage", None), "completion_tokens", None),
                    "reasoning_present": bool(
                        getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
                    ),
                }
                result = SpanAnnotationResponse.model_validate_json(raw, strict=True)
                annotations = []
                for span in result.annotations:
                    if not span.text or span.text not in content:
                        raise ValueError("Span is absent from the original content")
                    names = span.annotation_type
                    unique_names = set(names)
                    if not names or unique_names - allowed_categories or len(unique_names) != len(names):
                        raise ValueError("Unknown or repeated harm category name")

                    annotations.append({
                        "span_text": span.text,
                        "harm_category": names,
                    })
                return {
                    "raw_output": raw,
                    "annotations": annotations,
                    "llm_error": None,
                    **diagnostics,
                }
            except Exception as exc:
                if isinstance(exc, ValidationError) and raw is not None and not raw.strip():
                    error = (
                        "GenerationLengthLimit"
                        if diagnostics["finish_reason"] == "length"
                        else "EmptyFinalAnswer"
                    )
                else:
                    error = type(exc).__name__
                if attempt + 1 < self.max_retries:
                    if diagnostics["finish_reason"] == "length":
                        usage = getattr(response, "usage", None)
                        prompt_tokens = getattr(usage, "prompt_tokens", None)
                        if prompt_tokens is not None:
                            next_budget = min(
                                max_tokens + 2048,
                                retry_ceiling,
                                context_limit - prompt_tokens,
                            )
                            if next_budget > max_tokens:
                                max_tokens = next_budget

                    time.sleep(self.retry_delay)

        return {"raw_output": raw, "annotations": None, "llm_error": error, **diagnostics}
