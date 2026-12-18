from pydantic import ConfigDict

from lre.core.models import GenerateRequest


class ApiGenerateRequest(GenerateRequest):
    model_config = ConfigDict(extra="forbid")
