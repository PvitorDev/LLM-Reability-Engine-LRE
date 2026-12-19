class LREError(Exception):
    pass


class ContextError(LREError):
    pass


class ContextBudgetExceededError(ContextError):
    pass


class ContextSessionAlreadyExistsError(ContextError):
    pass


class ContextSessionNotFoundError(ContextError):
    pass


class MemoryIntegrityError(ContextError):
    pass


class ContextPersistenceError(ContextError):
    pass


class ConfigurationError(LREError):
    pass


class ProviderError(LREError):
    pass


class ProviderUnavailableError(ProviderError):
    pass


class CircuitOpenError(ProviderUnavailableError):
    pass


class ProviderAuthenticationError(ProviderError):
    pass


class ProviderTimeoutError(ProviderError):
    pass


class ProviderRateLimitError(ProviderError):
    pass


class ProviderResponseError(ProviderError):
    pass


class ProviderResponseTooLargeError(ProviderResponseError):
    pass


class ProviderStreamingUnsupportedError(ProviderError):
    pass


class ProviderFallbackError(ProviderError):
    pass


class ModelRoutingError(LREError):
    pass


class GuardrailConfigurationError(LREError):
    pass


class GuardrailViolationError(LREError):
    def __init__(self, message: str, *, code: str, execution_id: str) -> None:
        super().__init__(message)
        self.code = code
        self.execution_id = execution_id


class ExecutionTimeoutError(GuardrailViolationError):
    pass


class ExecutionInterruptedError(GuardrailViolationError):
    pass


class ToolCallValidationError(GuardrailViolationError):
    pass


class SessionLimitError(ContextError):
    pass
