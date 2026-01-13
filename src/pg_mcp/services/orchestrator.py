"""Query orchestrator for coordinating the complete query flow.

This module provides the QueryOrchestrator class that coordinates all components
of the query processing pipeline: SQL generation, validation, execution, and result
validation. It implements retry logic, error handling, and request tracking.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from asyncpg import Pool

from pg_mcp.cache.schema_cache import SchemaCache
from pg_mcp.config.settings import ResilienceConfig, ValidationConfig
from pg_mcp.models.errors import (
    DatabaseError,
    ErrorCode,
    ErrorDetail,
    LLMError,
    LLMTimeoutError,
    LLMUnavailableError,
    PgMcpError,
    QuestionTooLongError,
    SchemaLoadError,
    SecurityViolationError,
    SQLParseError,
    ExecutionTimeoutError,
)
from pg_mcp.models.query import (
    QueryRequest,
    QueryResponse,
    QueryResult,
    ReturnType,
    ValidationResult,
)
from pg_mcp.resilience.circuit_breaker import CircuitBreaker
from pg_mcp.resilience.rate_limiter import MultiRateLimiter
from pg_mcp.resilience.retry import calculate_backoff_delay, retry_async
from pg_mcp.observability.metrics import MetricsCollector
from pg_mcp.observability.tracing import request_context
from pg_mcp.services.result_validator import ResultValidator
from pg_mcp.services.sql_executor import SQLExecutor
from pg_mcp.services.sql_generator import SQLGenerator
from pg_mcp.services.sql_validator import SQLValidator

logger = logging.getLogger(__name__)


class QueryOrchestrator:
    """Orchestrates the complete query processing pipeline.

    This class coordinates SQL generation, validation, execution, and result
    validation. It implements retry logic with error feedback, circuit breaker
    pattern for fault tolerance, and comprehensive error handling.

    Example:
        >>> orchestrator = QueryOrchestrator(
        ...     sql_generator=generator,
        ...     sql_validator=validator,
        ...     sql_executors={"mydb": executor},
        ...     result_validator=result_validator,
        ...     schema_cache=cache,
        ...     pools={"mydb": pool},
        ...     resilience_config=resilience_config,
        ...     validation_config=validation_config,
        ... )
        >>> response = await orchestrator.execute_query(QueryRequest(
        ...     question="How many users?",
        ...     database="mydb"
        ... ))
    """

    def __init__(
        self,
        sql_generator: SQLGenerator,
        sql_validator: SQLValidator,
        sql_executors: dict[str, SQLExecutor],
        result_validator: ResultValidator,
        schema_cache: SchemaCache,
        pools: dict[str, Pool],
        resilience_config: ResilienceConfig,
        validation_config: ValidationConfig,
        metrics: MetricsCollector | None = None,
        rate_limiter: MultiRateLimiter | None = None,
    ) -> None:
        """Initialize query orchestrator.

        Args:
            sql_generator: SQL generation service.
            sql_validator: SQL validation service.
            sql_executors: SQL execution services by database name.
            result_validator: Result validation service.
            schema_cache: Schema cache instance.
            pools: Dictionary mapping database names to connection pools.
            resilience_config: Resilience configuration for retries and circuit breaker.
            validation_config: Validation configuration including thresholds.
            metrics: Optional metrics collector.
            rate_limiter: Optional rate limiter for LLM and DB operations.
        """
        self.sql_generator = sql_generator
        self.sql_validator = sql_validator
        self.sql_executors = sql_executors
        self.result_validator = result_validator
        self.schema_cache = schema_cache
        self.pools = pools
        self.resilience_config = resilience_config
        self.validation_config = validation_config
        self.metrics = metrics
        self.rate_limiter = rate_limiter

        # Create circuit breaker for LLM calls
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=resilience_config.circuit_breaker_threshold,
            recovery_timeout=resilience_config.circuit_breaker_timeout,
        )

        # Lifecycle tracking for in-flight requests
        self._active_requests = 0
        self._active_requests_lock = asyncio.Lock()
        self._no_active_requests = asyncio.Event()
        self._no_active_requests.set()
        self._close_lock = asyncio.Lock()
        self._closing = False
        self._closed = False

    async def execute_query(self, request: QueryRequest) -> QueryResponse:
        """Execute complete query flow from question to results.

        This method orchestrates the entire pipeline:
        1. Generate request_id for tracking
        2. Resolve and validate database name
        3. Load schema from cache
        4. Generate and validate SQL with retry logic
        5. Execute SQL (if return_type == RESULT)
        6. Validate results (optional)
        7. Return structured response

        Args:
            request: Query request containing question and parameters.

        Returns:
            QueryResponse: Complete response with SQL, results, or error information.

        Example:
            >>> response = await orchestrator.execute_query(
            ...     QueryRequest(question="Count all users", return_type="result")
            ... )
            >>> if response.success:
            ...     print(f"Found {response.data.row_count} rows")
        """
        request_id = str(uuid.uuid4())
        start_time = time.monotonic()
        status = "error"
        database_label = request.database or "unknown"
        tokens_used: int = 0
        total_tokens: int = 0

        if self._closing or self._closed:
            error = LLMUnavailableError(
                message="服务正在关闭，暂不接受新请求",
                details={"closing": self._closing, "closed": self._closed},
            )
            status = error.code.value
            logger.warning(
                "Rejecting query because orchestrator is closing",
                extra={"request_id": request_id},
            )
            if self.metrics:
                self.metrics.increment_query_request(
                    status=status,
                    database=database_label,
                )
                self.metrics.query_duration.observe(time.monotonic() - start_time)
            return QueryResponse(
                success=False,
                generated_sql=None,
                validation=None,
                data=None,
                error=ErrorDetail(
                    code=error.code,
                    message=error.message,
                    details=error.details,
                ),
                confidence=0,
                tokens_used=total_tokens,
            )

        logger.info(
            "Starting query execution",
            extra={"request_id": request_id, "question": request.question[:100]},
        )

        async with request_context(request_id), self._track_request():
            try:
                # Step 0: Enforce question length limits
                if len(request.question) > self.validation_config.max_question_length:
                    raise QuestionTooLongError(
                        message="Question exceeds maximum allowed length",
                        details={
                            "max_length": self.validation_config.max_question_length,
                            "actual_length": len(request.question),
                        },
                    )

                # Step 1: Resolve database name
                database_name = self._resolve_database(request.database)
                database_label = database_name
                logger.debug(
                    "Resolved database",
                    extra={"request_id": request_id, "database": database_name},
                )

                # Step 2: Get schema from cache
                schema = self.schema_cache.get(database_name)
                if schema is None:
                    pool = self.pools.get(database_name)
                    if pool is None:
                        raise DatabaseError(
                            message=f"No connection pool available for database '{database_name}'",
                            details={"database": database_name},
                        )
                    try:
                        schema = await self.schema_cache.load(database_name, pool)
                    except Exception as e:
                        raise SchemaLoadError(
                            message=f"Failed to load schema for database '{database_name}': {e!s}",
                            details={"database": database_name, "error": str(e)},
                        ) from e

                logger.debug(
                    "Schema loaded",
                    extra={
                        "request_id": request_id,
                        "database": database_name,
                        "tables": len(schema.tables),
                    },
                )

                # Step 3: Generate and validate SQL with retry logic
                generated_sql, validation_result, gen_tokens = await self._generate_sql_with_retry(
                    question=request.question,
                    schema=schema,
                    request_id=request_id,
                )
                total_tokens = gen_tokens or 0

                # Step 4: If return_type is SQL, return early
                if request.return_type == ReturnType.SQL:
                    logger.info(
                        "Returning SQL only",
                        extra={"request_id": request_id, "sql_length": len(generated_sql)},
                    )
                    status = "success"
                    return QueryResponse(
                        success=True,
                        generated_sql=generated_sql,
                        validation=validation_result,
                        data=None,
                        error=None,
                        confidence=100,
                        tokens_used=tokens_used,
                    )

                # Step 5: Execute SQL
                logger.debug("Executing SQL", extra={"request_id": request_id})
                executor = self.sql_executors.get(database_name)
                if executor is None:
                    raise DatabaseError(
                        message=f"No SQL executor available for database '{database_name}'",
                        details={"database": database_name},
                    )

                # 选择执行超时：优先使用安全配置，其次 DB command_timeout，最后默认值
                def _as_timeout(value: object) -> float:
                    if isinstance(value, (int, float)):
                        return float(value)
                    return 0.0

                sec_conf = getattr(executor, "security_config", None)
                db_timeout = _as_timeout(getattr(getattr(executor, "db_config", None), "command_timeout", 0))
                security_timeout = _as_timeout(getattr(sec_conf, "max_execution_time", 0))
                # 按优先级选择超时：安全配置 > DB command_timeout > 默认 30s
                def _first_positive(*candidates: float) -> float:
                    for c in candidates:
                        if c and c > 0:
                            return c
                    return 30.0

                timeout_seconds = _first_positive(security_timeout, db_timeout, 30.0)
                logger.debug(
                    "Resolved execution timeout",
                    extra={
                        "request_id": request_id,
                        "security_timeout": security_timeout,
                        "db_command_timeout": db_timeout,
                        "effective_timeout": timeout_seconds,
                    },
                )
                results, total_count, execution_time_ms = await self._execute_with_retry(
                    executor=executor,
                    sql=generated_sql,
                    timeout_seconds=timeout_seconds,
                    request_id=request_id,
                )

                if self.metrics:
                    self.metrics.observe_db_query_duration(execution_time_ms / 1000.0)

                logger.info(
                    "SQL executed successfully",
                    extra={
                        "request_id": request_id,
                        "row_count": total_count,
                        "execution_time_ms": execution_time_ms,
                    },
                )

                # Step 6: Validate results (non-blocking, failures don't fail the request)
                result_confidence, validation_tokens = await self._validate_results_safely(
                    question=request.question,
                    sql=generated_sql,
                    results=results,
                    row_count=total_count,
                    request_id=request_id,
                )
                if validation_tokens:
                    total_tokens += validation_tokens

                # Step 7: Build successful response
                query_result = QueryResult(
                    columns=list(results[0].keys()) if results else [],
                    rows=results,
                    row_count=len(results),
                    execution_time_ms=execution_time_ms,
                )

                status = "success"
                return QueryResponse(
                    success=True,
                    generated_sql=generated_sql,
                    validation=validation_result,
                    data=query_result,
                    error=None,
                    confidence=result_confidence,
                    tokens_used=total_tokens,
                )

            except PgMcpError as e:
                status = e.code.value
                logger.warning(
                    "Query execution failed with known error",
                    extra={
                        "request_id": request_id,
                        "error_code": e.code,
                        "error_message": str(e),
                    },
                )
                return QueryResponse(
                    success=False,
                    generated_sql=None,
                    validation=None,
                    data=None,
                    error=ErrorDetail(
                        code=e.code,
                        message=e.message,
                        details=e.details,
                    ),
                    confidence=0,
                    tokens_used=total_tokens,
                )
            except Exception as e:
                status = ErrorCode.INTERNAL_ERROR.value
                logger.exception(
                    "Query execution failed with unexpected error",
                    extra={"request_id": request_id},
                )
                return QueryResponse(
                    success=False,
                    generated_sql=None,
                    validation=None,
                    data=None,
                    error=ErrorDetail(
                        code=ErrorCode.INTERNAL_ERROR,
                        message=f"Internal server error: {e!s}",
                        details={"error_type": type(e).__name__},
                    ),
                    confidence=0,
                    tokens_used=total_tokens,
                )
            finally:
                if self.metrics:
                    self.metrics.increment_query_request(
                        status=status,
                        database=database_label,
                    )
                    self.metrics.query_duration.observe(time.monotonic() - start_time)

    @asynccontextmanager
    async def _track_request(self) -> AsyncIterator[None]:
        """Track in-flight requests for graceful shutdown."""
        async with self._active_requests_lock:
            self._active_requests += 1
            self._no_active_requests.clear()
        try:
            yield
        finally:
            async with self._active_requests_lock:
                self._active_requests -= 1
                if self._active_requests <= 0:
                    self._active_requests = 0
                    self._no_active_requests.set()

    async def _get_active_request_count(self) -> int:
        """Get active request count with lock protection."""
        async with self._active_requests_lock:
            return self._active_requests

    def _resolve_database(self, database: str | None) -> str:
        """Resolve database name from request or auto-select.

        If database is specified, validate it exists.
        If not specified and only one database available, auto-select it.

        Args:
            database: Database name from request (optional).

        Returns:
            str: Resolved database name.

        Raises:
            DatabaseError: If database is invalid or cannot be auto-selected.

        Example:
            >>> name = orchestrator._resolve_database("mydb")  # Validates "mydb" exists
            >>> name = orchestrator._resolve_database(None)  # Auto-selects if only one DB
        """
        if database is not None:
            # Validate specified database exists
            if database not in self.pools:
                raise DatabaseError(
                    message=f"Database '{database}' not found",
                    details={
                        "requested_database": database,
                        "available_databases": list(self.pools.keys()),
                    },
                )
            return database

        # Auto-select if only one database available
        available_dbs = list(self.pools.keys())
        if len(available_dbs) == 0:
            raise DatabaseError(
                message="No databases configured",
                details={},
            )
        if len(available_dbs) == 1:
            return available_dbs[0]

        # Multiple databases, must specify
        raise DatabaseError(
            message="Multiple databases available, please specify which to query",
            details={"available_databases": available_dbs},
        )

    async def _generate_sql_with_retry(
        self,
        question: str,
        schema: Any,
        request_id: str,
    ) -> tuple[str, ValidationResult, int | None]:
        """Generate and validate SQL with retry logic on validation failures.

        This method implements a retry loop that:
        1. Checks circuit breaker state
        2. Generates SQL using LLM
        3. Validates the generated SQL
        4. On validation failure, retries with error feedback
        5. Records success/failure to circuit breaker

        Args:
            question: User's natural language question.
            schema: Database schema for context.
            request_id: Request ID for tracking.

        Returns:
            tuple: (generated_sql, validation_result, tokens_used)

        Raises:
            LLMError: If circuit breaker is open or generation fails.
            SecurityViolationError: If SQL fails validation after all retries.
            SQLParseError: If SQL cannot be parsed.

        Example:
            >>> sql, validation, tokens = await orchestrator._generate_sql_with_retry(
            ...     question="Count users",
            ...     schema=db_schema,
            ...     request_id="123",
            ... )
        """
        # Check circuit breaker
        if not self.circuit_breaker.allow_request():
            raise LLMError(
                message="SQL generation service is temporarily unavailable (circuit breaker open)",
                details={
                    "circuit_state": self.circuit_breaker.state,
                    "failure_count": self.circuit_breaker.failure_count,
                },
            )

        previous_sql: str | None = None
        error_feedback: str | None = None
        max_retries = self.resilience_config.max_retries
        tokens_used: int | None = None

        for attempt in range(max_retries + 1):
            try:
                logger.debug(
                    "Generating SQL",
                    extra={
                        "request_id": request_id,
                        "attempt": attempt + 1,
                        "max_retries": max_retries + 1,
                    },
                )

                # Generate SQL (rate limited + metrics)
                llm_start = time.monotonic()
                try:
                    if self.rate_limiter:
                        async with self.rate_limiter.for_llm():
                            generated_sql, gen_tokens = await self.sql_generator.generate(
                                question=question,
                                schema=schema,
                                previous_attempt=previous_sql,
                                error_feedback=error_feedback,
                            )
                    else:
                        generated_sql, gen_tokens = await self.sql_generator.generate(
                            question=question,
                            schema=schema,
                            previous_attempt=previous_sql,
                            error_feedback=error_feedback,
                        )
                    if self.metrics:
                        self.metrics.increment_llm_call(operation="generate_sql", status="success")
                finally:
                    if self.metrics:
                        self.metrics.observe_llm_latency(
                            operation="generate_sql",
                            duration=time.monotonic() - llm_start,
                        )
                if gen_tokens is not None:
                    tokens_used = (tokens_used or 0) + gen_tokens

                # Note: tokens_used would come from LLM response metadata if available
                # For now, we don't extract it, but it can be added later

                logger.debug(
                    "SQL generated",
                    extra={
                        "request_id": request_id,
                        "sql_length": len(generated_sql),
                    },
                )

                # Validate SQL
                try:
                    self.sql_validator.validate_or_raise(generated_sql)
                except (SecurityViolationError, SQLParseError) as validation_error:
                    if self.metrics:
                        self.metrics.increment_sql_rejected(reason=validation_error.code.value)
                    if attempt < max_retries:
                        # Record as failure and retry with feedback
                        logger.warning(
                            "SQL validation failed, retrying with feedback",
                            extra={
                                "request_id": request_id,
                                "attempt": attempt + 1,
                                "error": str(validation_error),
                            },
                        )
                        previous_sql = generated_sql
                        error_feedback = str(validation_error)
                        delay = calculate_backoff_delay(
                            attempt,
                            initial_delay=self.resilience_config.retry_delay,
                            backoff_factor=self.resilience_config.backoff_factor,
                        )
                        if delay > 0:
                            await asyncio.sleep(delay)
                        continue
                    else:
                        # Out of retries, record failure and raise
                        self.circuit_breaker.record_failure()
                        logger.error(
                            "SQL validation failed after all retries",
                            extra={
                                "request_id": request_id,
                                "attempts": attempt + 1,
                                "error": str(validation_error),
                            },
                        )
                        raise

                # Validation successful
                self.circuit_breaker.record_success()
                logger.info(
                    "SQL generated and validated successfully",
                    extra={
                        "request_id": request_id,
                        "attempts": attempt + 1,
                    },
                )

                # Build validation result
                validation_result = ValidationResult(
                    is_valid=True,
                    is_select=True,
                    allows_data_modification=False,
                    uses_blocked_functions=[],
                    error_message=None,
                )

                return generated_sql, validation_result, tokens_used

            except (LLMTimeoutError, LLMUnavailableError) as llm_error:
                if self.metrics:
                    self.metrics.increment_llm_call(operation="generate_sql", status="error")
                if attempt < max_retries:
                    logger.warning(
                        "LLM call failed, retrying",
                        extra={
                            "request_id": request_id,
                            "attempt": attempt + 1,
                            "error": str(llm_error),
                        },
                    )
                    delay = calculate_backoff_delay(
                        attempt,
                        initial_delay=self.resilience_config.retry_delay,
                        backoff_factor=self.resilience_config.backoff_factor,
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                self.circuit_breaker.record_failure()
                raise
            except (SecurityViolationError, SQLParseError):
                if self.metrics:
                    self.metrics.increment_llm_call(operation="generate_sql", status="error")
                # Validation errors already handled (or exhausted retries)
                raise
            except LLMError:
                # LLM errors mark circuit breaker failure
                if self.metrics:
                    self.metrics.increment_llm_call(operation="generate_sql", status="error")
                self.circuit_breaker.record_failure()
                raise
            except Exception as e:
                # Unexpected error during generation
                if self.metrics:
                    self.metrics.increment_llm_call(operation="generate_sql", status="error")
                self.circuit_breaker.record_failure()
                logger.exception(
                    "Unexpected error during SQL generation",
                    extra={"request_id": request_id},
                )
                raise LLMError(
                    message=f"SQL generation failed unexpectedly: {e!s}",
                    details={"error_type": type(e).__name__},
                ) from e

        # Should not reach here, but just in case
        self.circuit_breaker.record_failure()
        raise LLMError(
            message="SQL generation failed after all retry attempts",
            details={"max_retries": max_retries},
        )

    async def _execute_with_retry(
        self,
        executor: SQLExecutor,
        sql: str,
        timeout_seconds: float,
        request_id: str,
    ) -> tuple[list[dict[str, Any]], int, float]:
        """对 SQL 执行进行重试与退避（用于瞬时故障）。"""

        async def _operation() -> tuple[list[dict[str, Any]], int, float]:
            start = time.monotonic()
            try:
                if self.rate_limiter:
                    async with self.rate_limiter.for_queries():
                        results, total_count = await asyncio.wait_for(
                            executor.execute(sql), timeout=timeout_seconds
                        )
                else:
                    results, total_count = await asyncio.wait_for(
                        executor.execute(sql), timeout=timeout_seconds
                    )
            except asyncio.TimeoutError as exc:
                raise ExecutionTimeoutError(
                    message=f"Query execution exceeded {timeout_seconds}s timeout",
                    details={"timeout_seconds": timeout_seconds},
                ) from exc
            execution_time_ms = (time.monotonic() - start) * 1000.0
            return results, total_count, execution_time_ms

        def _on_retry(attempt: int, exc: Exception, delay: float) -> None:
            logger.warning(
                "SQL execution failed, retrying",
                extra={
                    "request_id": request_id,
                    "attempt": attempt,
                    "delay_seconds": delay,
                    "error": str(exc),
                },
            )

        return await retry_async(
            _operation,
            max_retries=self.resilience_config.max_retries,
            initial_delay=self.resilience_config.retry_delay,
            backoff_factor=self.resilience_config.backoff_factor,
            retry_on=(DatabaseError, ExecutionTimeoutError, asyncio.TimeoutError),
            on_retry=_on_retry,
        )

    async def _validate_results_safely(
        self,
        question: str,
        sql: str,
        results: list[dict[str, Any]],
        row_count: int,
        request_id: str,
    ) -> tuple[int, int | None]:
        """Validate query results with error handling (non-blocking).

        This method attempts to validate results using LLM, but failures
        don't cause the overall query to fail. Returns a confidence score.

        Args:
            question: User's original question.
            sql: Generated SQL query.
            results: Query results.
            row_count: Total row count.
            request_id: Request ID for tracking.

        Returns:
            tuple[int, int | None]: 置信度 (0-100) 与 token 数（可能为 None）。失败时返回保守置信度 60。

        Example:
            >>> confidence = await orchestrator._validate_results_safely(
            ...     question="Count users",
            ...     sql="SELECT COUNT(*) FROM users",
            ...     results=[{"count": 42}],
            ...     row_count=1,
            ...     request_id="123",
            ... )
        """
        if not self.validation_config.enabled:
            return 100, None

        tokens_snapshot: int | None = None
        try:
            logger.debug(
                "Validating results",
                extra={"request_id": request_id},
            )

            llm_start = time.monotonic()
            try:
                if self.rate_limiter:
                    async with self.rate_limiter.for_llm():
                        validation_result, tokens_used = await self.result_validator.validate(
                            question=question,
                            sql=sql,
                            results=results,
                            row_count=row_count,
                        )
                else:
                    validation_result, tokens_used = await self.result_validator.validate(
                        question=question,
                        sql=sql,
                        results=results,
                        row_count=row_count,
                    )
                tokens_snapshot = tokens_used
                if self.metrics:
                    self.metrics.increment_llm_call(operation="validate_result", status="success")
            finally:
                if self.metrics:
                    self.metrics.observe_llm_latency(
                        operation="validate_result",
                        duration=time.monotonic() - llm_start,
                    )

            logger.info(
                "Result validation completed",
                extra={
                    "request_id": request_id,
                    "confidence": validation_result.confidence,
                    "is_acceptable": validation_result.is_acceptable,
                },
            )

            return validation_result.confidence, tokens_used

        except Exception as e:
            # Log but don't fail the query
            logger.warning(
                "Result validation failed, continuing with default confidence",
                extra={
                    "request_id": request_id,
                    "error": str(e),
                },
            )
            if self.metrics:
                self.metrics.increment_llm_call(operation="validate_result", status="error")
            # 默认返回保守置信度，避免误导
            return 60, tokens_snapshot

    async def close(self, timeout: float | None = 5.0) -> None:
        """关闭编排器持有的 LLM 客户端连接。"""
        async with self._close_lock:
            if self._closed:
                return
            self._closing = True
            try:
                if timeout is None:
                    await self._no_active_requests.wait()
                else:
                    await asyncio.wait_for(self._no_active_requests.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                logger.warning(
                    "Timed out waiting for active requests to finish before close",
                    extra={"timeout": timeout},
                )

            active_requests = await self._get_active_request_count()
            if active_requests > 0:
                logger.warning(
                    "Active requests remain; skipping LLM client close",
                    extra={"active_requests": active_requests, "timeout": timeout},
                )
                return

            try:
                await self.sql_generator.close()
            except Exception as e:
                logger.warning("Failed to close SQL generator", extra={"error": str(e)})
            try:
                await self.result_validator.close()
            except Exception as e:
                logger.warning("Failed to close result validator", extra={"error": str(e)})
            self._closed = True

    @staticmethod
    def _get_current_time_ms() -> float:
        """Get current time in milliseconds.

        Returns:
            float: Current time in milliseconds since epoch.
        """
        import time

        return time.time() * 1000
