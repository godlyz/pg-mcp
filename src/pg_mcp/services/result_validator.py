"""Result validation service using an OpenAI-compatible LLM for query result verification.

This module provides the ResultValidator class that uses an OpenAI-compatible LLM to validate
whether query results correctly match the user's original question.
"""

import json
import logging
from typing import TYPE_CHECKING, Any

from openai import AsyncOpenAI

from pg_mcp.config.settings import LLMConfig, ValidationConfig
from pg_mcp.models.errors import LLMError, LLMTimeoutError, LLMUnavailableError
from pg_mcp.models.query import ResultValidationResult
from pg_mcp.prompts.result_validation import (
    RESULT_VALIDATION_SYSTEM_PROMPT,
    build_validation_prompt,
)

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion


logger = logging.getLogger(__name__)


class ResultValidator:
    """Result validator using an OpenAI-compatible LLM for query result verification.

    This class handles the interaction with OpenAI's API to validate whether
    query results correctly answer the user's original question. It provides
    confidence scoring and suggestions for improvement.

    Example:
        >>> config = LLMConfig(api_key="your-key", model="gpt-4")
        >>> validation_config = ValidationConfig(confidence_threshold=70)
        >>> validator = ResultValidator(config, validation_config)
        >>> result = await validator.validate(
        ...     question="How many users registered today?",
        ...     sql="SELECT COUNT(*) FROM users WHERE created_at >= CURRENT_DATE",
        ...     results=[{"count": 42}],
        ...     row_count=1
        ... )
    """

    def __init__(
        self,
        llm_config: LLMConfig,
        validation_config: ValidationConfig,
    ) -> None:
        """Initialize result validator with LLM and validation configuration.

        Args:
            llm_config: LLM configuration including API key and model settings.
            validation_config: Validation configuration including thresholds and timeouts.
        """
        self.llm_config = llm_config
        self.validation_config = validation_config
        client_kwargs = {
            "api_key": llm_config.api_key.get_secret_value(),
            "timeout": validation_config.timeout_seconds,
        }
        if llm_config.base_url:
            client_kwargs["base_url"] = llm_config.base_url
        self.client = AsyncOpenAI(**client_kwargs)

    async def close(self) -> None:
        """关闭底层 LLM 客户端连接。"""
        try:
            is_closed = getattr(self.client, "is_closed", None)
            if callable(is_closed) and is_closed():
                return
            await self.client.close()
        except Exception as e:
            logger.warning(
                "Failed to close LLM client",
                extra={"error": str(e)},
            )

    async def validate(
        self,
        question: str,
        sql: str,
        results: list[dict[str, Any]],
        row_count: int,
    ) -> tuple[ResultValidationResult, int | None]:
        """Validate query results并返回 token 消耗。

        This method sends the question, SQL, and results to the LLM API
        and gets a confidence assessment of whether the results correctly
        answer the question.

        Args:
            question: The user's original natural language question.
            sql: The SQL query that was executed.
            results: Query results (will be sampled if too large).
            row_count: Total number of rows in the complete result set.

        Returns:
            tuple[ResultValidationResult, int | None]: 验证结果与 token 数（无 usage 时为 None）。

        Raises:
            LLMError: If validation fails or response is invalid.
            LLMTimeoutError: If the API request times out.
            LLMUnavailableError: If the API is unavailable or authentication fails.

        Example:
            >>> result = await validator.validate(
            ...     question="Count active users",
            ...     sql="SELECT COUNT(*) FROM users WHERE status = 'active'",
            ...     results=[{"count": 150}],
            ...     row_count=1
            ... )
            >>> print(f"Confidence: {result.confidence}%")
            >>> print(f"Acceptable: {result.is_acceptable}")
        """
        # If validation is disabled, return high confidence result
        if not self.validation_config.enabled:
            return (
                ResultValidationResult(
                    confidence=100,
                    explanation="Validation is disabled in configuration",
                    suggestion=None,
                    is_acceptable=True,
                ),
                None,
            )

        # Sample results to avoid sending too much data to LLM
        sample_results = results[: self.validation_config.sample_rows]

        # Build the validation prompt
        prompt = build_validation_prompt(
            question=question,
            sql=sql,
            results=sample_results,
            row_count=row_count,
        )

        try:
            # Call LLM API with structured JSON output
            response: ChatCompletion = await self.client.chat.completions.create(
                model=self.llm_config.model,
                messages=[
                    {"role": "system", "content": RESULT_VALIDATION_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=500,
                temperature=0.0,  # Use deterministic output for validation
                response_format={"type": "json_object"},  # Ensure JSON response
            )

            # Extract and parse the response
            if not response.choices:
                raise LLMError(
                    message="LLM returned empty response for result validation",
                    details={"response": response.model_dump()},
                )

            content = response.choices[0].message.content
            if not content:
                raise LLMError(
                    message="LLM returned empty message content for result validation",
                    details={"response": response.model_dump()},
                )

            # Parse JSON response
            try:
                result_dict = json.loads(content)
            except json.JSONDecodeError as e:
                # If JSON parsing fails, return moderate confidence with error explanation
                return (
                    ResultValidationResult(
                        confidence=60,
                        explanation=f"Validation response parsing failed: {e!s}",
                        suggestion="Unable to parse LLM response, manual verification recommended",
                        is_acceptable=False,
                    ),
                    None,
                )

            # Extract fields from response
            confidence = result_dict.get("confidence", 50)
            explanation = result_dict.get("explanation", "No explanation provided")
            suggestion = result_dict.get("suggestion")

            # Validate confidence is within bounds
            if not isinstance(confidence, int) or not (0 <= confidence <= 100):
                confidence = (
                    max(0, min(100, int(confidence)))
                    if isinstance(confidence, (int, float))
                    else 50
                )

            # Determine if result is acceptable based on threshold
            is_acceptable = confidence >= self.validation_config.confidence_threshold

            tokens_used = None
            usage = getattr(response, "usage", None)
            total_tokens = getattr(usage, "total_tokens", None) if usage else None
            if isinstance(total_tokens, int):
                tokens_used = total_tokens

            return (
                ResultValidationResult(
                    confidence=confidence,
                    explanation=explanation,
                    suggestion=suggestion,
                    is_acceptable=is_acceptable,
                ),
                tokens_used,
            )

        except TimeoutError as e:
            timeout = self.validation_config.timeout_seconds
            raise LLMTimeoutError(
                message=f"Result validation timed out after {timeout}s",
                details={"timeout": timeout},
            ) from e
        except json.JSONDecodeError as e:
            # This should be caught above, but kept for safety
            return (
                ResultValidationResult(
                    confidence=60,
                    explanation=f"JSON parsing error: {e!s}",
                    suggestion=None,
                    is_acceptable=False,
                ),
                None,
            )
        except LLMError:
            # Re-raise LLM errors as-is
            raise
        except Exception as e:
            # Handle various LLM errors
            error_msg = str(e)
            if "authentication" in error_msg.lower() or "api_key" in error_msg.lower():
                raise LLMUnavailableError(
                    message="LLM API authentication failed - check API key",
                    details={"error": error_msg},
                ) from e
            if "rate_limit" in error_msg.lower():
                raise LLMUnavailableError(
                    message="LLM API rate limit exceeded",
                    details={"error": error_msg},
                ) from e
            raise LLMError(
                message=f"Result validation failed: {error_msg}",
                details={"error": error_msg},
            ) from e
