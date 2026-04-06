from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = Field(default="Receipt AI")
    debug: bool = Field(default=False)

    @field_validator("app_name")
    @classmethod
    def validate_app_name(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("app_name cannot be empty")
        return v


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_name: str = "naver-clova-ix/donut-base-finetuned-cord-v2"
    device: str = Field("cpu", description="torch device to run inference on")
    max_file_size_mb: int = Field(10, ge=1, description="Maximum upload size in megabytes")
    min_dimension_px: int = Field(600, ge=1, description="Minimum required image dimension")
    supported_content_types: List[str] = Field(
        default_factory=lambda: ["image/jpeg", "image/png", "image/jpg"],
        description="Accepted MIME types for uploaded receipts",
    )
    storage_dir: str = Field("storage/receipts", description="Directory for persisted receipts")
    inference_timeout_seconds: int = Field(45, ge=1)
    max_generation_length: int = Field(512, ge=8)
    task_prompt: str = Field("<s_cord-v2>", description="Prompt passed to Donut decoder")
    log_level: str = Field("INFO")
    load_model_on_startup: bool = True
    mock_model: bool = Field(
        False,
        description="Use lightweight mock model. Helpful for tests and local development without checkpoint.",
    )
    environment: str = Field("development")

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @field_validator("device")
    def normalize_device(cls, value: str) -> str:
        return value.lower()

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
