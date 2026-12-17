from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class LRESettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LRE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "LLM Reliability Engine"
    environment: str = "development"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"


@lru_cache
def get_settings() -> LRESettings:
    return LRESettings()
