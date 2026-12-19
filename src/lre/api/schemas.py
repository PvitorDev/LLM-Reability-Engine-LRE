from fastapi import HTTPException
from pydantic import ConfigDict, Field

from lre.config.settings import LRESettings
from lre.core.models import GenerateRequest, GenerationInput


class ApiGenerateRequest(GenerationInput):
    model_config = ConfigDict(extra="forbid")
    provider: str = Field(min_length=1)

    def resolve(self, settings: LRESettings) -> GenerateRequest:
        defaults = {
            "anthropic": settings.anthropic_model,
            "gemini": settings.gemini_model,
            "openai": settings.openai_model,
            "ollama": settings.ollama_model,
        }
        default = defaults.get(self.provider)
        if (self.provider in defaults and not default) or (
            self.model is not None and self.model != default
        ):
            raise HTTPException(status_code=422, detail="Model not configured")
        return GenerateRequest.model_validate({**self.model_dump(), "model": default})
