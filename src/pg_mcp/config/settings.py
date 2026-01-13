"""Configuration management for PostgreSQL MCP Server.

This module defines all configuration settings using Pydantic for validation
and type safety. Configuration is loaded from environment variables with
sensible defaults.
"""

import os
import re
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseConfig(BaseSettings):
    """PostgreSQL database connection configuration."""

    model_config = SettingsConfigDict(env_prefix="DATABASE_")

    host: str = Field(default="localhost", description="Database host")
    port: int = Field(default=5432, ge=1, le=65535, description="Database port")
    name: str = Field(default="postgres", description="Database name")
    user: str = Field(default="postgres", description="Database user")
    password: str = Field(default="", description="Database password")

    # Connection pool settings
    min_pool_size: int = Field(default=5, ge=1, le=100, description="Minimum pool size")
    max_pool_size: int = Field(default=20, ge=1, le=100, description="Maximum pool size")
    pool_timeout: float = Field(
        default=30.0, ge=1.0, le=300.0, description="Pool acquire timeout in seconds"
    )
    command_timeout: float = Field(
        default=30.0, ge=1.0, le=300.0, description="Command execution timeout in seconds"
    )

    @property
    def dsn(self) -> str:
        """Build PostgreSQL DSN connection string."""
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"

    @property
    def safe_dsn(self) -> str:
        """Build DSN with masked password for logging."""
        return f"postgresql://{self.user}:***@{self.host}:{self.port}/{self.name}"


class LLMConfig(BaseSettings):
    """LLM API configuration (OpenAI-compatible)."""

    model_config = SettingsConfigDict(env_prefix="LLM_")

    api_key: SecretStr = Field(default=SecretStr(""), description="LLM API key")
    base_url: str | None = Field(
        default=None,
        description="OpenAI-compatible base URL (leave empty for OpenAI default)",
    )
    model: str = Field(default="gpt-5.2-mini", description="Model to use for SQL generation")
    max_tokens: int = Field(
        default=2000,
        ge=100,
        le=65536,
        description="Maximum tokens in response",
    )
    temperature: float = Field(
        default=0.0, ge=0.0, le=2.0, description="Temperature for response randomness"
    )
    timeout: float = Field(
        default=30.0, ge=5.0, le=120.0, description="API request timeout in seconds"
    )

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, v: SecretStr) -> SecretStr:
        """Validate API key is not empty and has correct format."""
        api_key_str = v.get_secret_value()
        if not api_key_str or not api_key_str.strip():
            raise ValueError("LLM API key must not be empty")
        return v

    @field_validator("base_url", mode="before")
    @classmethod
    def normalize_base_url(cls, v: str | None) -> str | None:
        """Normalize empty base_url to None."""
        if v is None:
            return None
        if isinstance(v, str):
            cleaned = v.strip()
            return cleaned or None
        return v


class SecurityConfig(BaseSettings):
    """Security and access control configuration."""

    model_config = SettingsConfigDict(env_prefix="SECURITY_")

    allow_write_operations: bool = Field(
        default=False, description="Allow write operations (INSERT, UPDATE, DELETE)"
    )
    blocked_functions: list[str] = Field(
        default_factory=lambda: [
            "pg_sleep",
            "pg_read_file",
            "pg_write_file",
            "lo_import",
            "lo_export",
        ],
        description="List of blocked PostgreSQL functions",
    )
    blocked_tables: list[str] = Field(
        default_factory=list,
        description="List of blocked table names (case-insensitive)",
    )
    blocked_columns: list[str] = Field(
        default_factory=list,
        description="List of blocked column names or qualified names (table.column)",
    )
    allow_explain: bool = Field(
        default=False, description="Allow EXPLAIN statements for query plans"
    )
    max_rows: int = Field(default=10000, ge=1, le=100000, description="Maximum rows to return")
    max_execution_time: float = Field(
        default=30.0, ge=1.0, le=300.0, description="Maximum query execution time in seconds"
    )
    readonly_role: str | None = Field(
        default=None, description="PostgreSQL role to switch to for read-only access"
    )
    safe_search_path: str = Field(
        default="public", description="Safe search_path to set during query execution"
    )

    @field_validator("blocked_functions", mode="before")
    @classmethod
    def parse_blocked_functions(cls, v: str | list[str]) -> list[str]:
        """Parse comma-separated string or list."""
        if isinstance(v, str):
            return [f.strip() for f in v.split(",") if f.strip()]
        return v

    @field_validator("blocked_tables", "blocked_columns", mode="before")
    @classmethod
    def parse_blocked_lists(cls, v: str | list[str]) -> list[str]:
        """Parse comma-separated string or list for blocked tables/columns."""
        if isinstance(v, str):
            return [item.strip() for item in v.split(",") if item.strip()]
        return v


class ValidationConfig(BaseSettings):
    """Query validation configuration."""

    model_config = SettingsConfigDict(env_prefix="VALIDATION_")

    max_question_length: int = Field(
        default=10000, ge=1, le=50000, description="Maximum question length in characters"
    )
    min_confidence_score: int = Field(
        default=70, ge=0, le=100, description="Minimum confidence score (0-100)"
    )

    # Result validation settings
    enabled: bool = Field(default=True, description="Enable result validation using LLM")
    sample_rows: int = Field(
        default=5, ge=1, le=100, description="Number of sample rows to include in validation"
    )
    timeout_seconds: float = Field(
        default=10.0, ge=1.0, le=60.0, description="Result validation timeout in seconds"
    )
    confidence_threshold: int = Field(
        default=70, ge=0, le=100, description="Minimum confidence for acceptable results"
    )

    def model_post_init(self, __context: object) -> None:
        """Align confidence threshold with min_confidence_score if explicitly set."""
        fields_set = getattr(self, "__pydantic_fields_set__", set())
        if "confidence_threshold" not in fields_set and "min_confidence_score" in fields_set:
            self.confidence_threshold = self.min_confidence_score


class CacheConfig(BaseSettings):
    """Schema cache configuration."""

    model_config = SettingsConfigDict(env_prefix="CACHE_")

    schema_ttl: int = Field(
        default=3600, ge=60, le=86400, description="Schema cache TTL in seconds"
    )
    max_size: int = Field(default=100, ge=1, le=1000, description="Maximum cache entries")
    enabled: bool = Field(default=True, description="Enable schema caching")


class ResilienceConfig(BaseSettings):
    """Resilience and fault tolerance configuration."""

    model_config = SettingsConfigDict(env_prefix="RESILIENCE_")

    max_retries: int = Field(default=3, ge=0, le=10, description="Maximum retry attempts")
    retry_delay: float = Field(
        default=1.0, ge=0.1, le=10.0, description="Initial retry delay in seconds"
    )
    backoff_factor: float = Field(
        default=2.0, ge=1.0, le=10.0, description="Exponential backoff factor"
    )
    circuit_breaker_threshold: int = Field(
        default=5, ge=1, le=100, description="Failures before circuit opens"
    )
    circuit_breaker_timeout: float = Field(
        default=60.0, ge=10.0, le=300.0, description="Circuit breaker timeout in seconds"
    )
    query_concurrency_limit: int = Field(
        default=10, ge=1, le=1000, description="Max concurrent database queries"
    )
    llm_concurrency_limit: int = Field(
        default=5, ge=1, le=1000, description="Max concurrent LLM requests"
    )


class ObservabilityConfig(BaseSettings):
    """Observability and monitoring configuration."""

    model_config = SettingsConfigDict(env_prefix="OBSERVABILITY_")

    metrics_enabled: bool = Field(default=True, description="Enable Prometheus metrics")
    metrics_port: int = Field(
        default=9090, ge=1024, le=65535, description="Metrics HTTP server port"
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", description="Logging level"
    )
    log_format: Literal["json", "text"] = Field(default="text", description="Log format")


class Settings(BaseSettings):
    """Main application settings aggregating all config sections."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    environment: Literal["development", "staging", "production"] = Field(
        default="development", description="Application environment"
    )

    # Nested configurations
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    databases: list[DatabaseConfig] = Field(
        default_factory=list,
        description="All configured databases (primary first).",
    )
    llm: LLMConfig = Field(default_factory=LLMConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    resilience: ResilienceConfig = Field(default_factory=ResilienceConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)

    @property
    def is_production(self) -> bool:
        """Check if running in production environment."""
        return self.environment == "production"

    @property
    def is_development(self) -> bool:
        """Check if running in development environment."""
        return self.environment == "development"

    def model_post_init(self, __context: object) -> None:
        """Populate databases list with primary + any additional configs."""
        if self.databases:
            return
        additional = _load_additional_databases()
        self.databases = [self.database, *additional]

        names = [db.name for db in self.databases]
        if len(names) != len(set(names)):
            raise ValueError("Database names must be unique in settings")


# Global settings instance
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get or create global settings instance.

    Returns:
        Settings: The global settings instance.
    """
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Reset global settings instance. Useful for testing."""
    global _settings
    _settings = None


def _load_additional_databases() -> list[DatabaseConfig]:
    """Load additional database configs from environment variables.

    This supports prefixes like SECONDARY_DATABASE_* or ANALYTICS_DATABASE_*.
    """
    prefixes: set[str] = set()
    env = _load_environment()
    pattern = re.compile(
        r"(.+_DATABASE_)(HOST|PORT|NAME|USER|PASSWORD|MIN_POOL_SIZE|MAX_POOL_SIZE|POOL_TIMEOUT|COMMAND_TIMEOUT)$"
    )
    for key in env:
        if key.startswith("DATABASE_"):
            continue
        match = pattern.match(key)
        if match:
            prefixes.add(match.group(1))

    configs: list[DatabaseConfig] = []
    for prefix in sorted(prefixes):
        config = _load_database_config(prefix, env)
        if config is not None:
            configs.append(config)
    return configs


def _load_database_config(prefix: str, env: dict[str, str]) -> DatabaseConfig | None:
    """Build DatabaseConfig from environment variables with a given prefix."""
    normalized = prefix if prefix.endswith("_") else f"{prefix}_"
    def _get(suffix: str) -> str | None:
        return env.get(f"{normalized}{suffix}")

    has_any = any(
        _get(key) is not None
        for key in (
            "HOST",
            "PORT",
            "NAME",
            "USER",
            "PASSWORD",
            "MIN_POOL_SIZE",
            "MAX_POOL_SIZE",
            "POOL_TIMEOUT",
            "COMMAND_TIMEOUT",
        )
    )
    if not has_any:
        return None

    data: dict[str, str] = {}
    mapping = {
        "host": "HOST",
        "port": "PORT",
        "name": "NAME",
        "user": "USER",
        "password": "PASSWORD",
        "min_pool_size": "MIN_POOL_SIZE",
        "max_pool_size": "MAX_POOL_SIZE",
        "pool_timeout": "POOL_TIMEOUT",
        "command_timeout": "COMMAND_TIMEOUT",
    }
    for field_name, env_suffix in mapping.items():
        value = _get(env_suffix)
        if value is not None:
            data[field_name] = value

    return DatabaseConfig(**data)


def _load_environment() -> dict[str, str]:
    """Load environment variables, including values from .env if present."""
    env = _load_env_file(".env")
    env.update(os.environ)
    return env


def _load_env_file(path: str) -> dict[str, str]:
    """Parse a simple KEY=VALUE env file."""
    data: dict[str, str] = {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                value = value.strip().strip("\"'")  # remove simple quotes
                data[key.strip()] = value
    except FileNotFoundError:
        return {}
    return data
