class LREError(Exception):
    pass


class ConfigurationError(LREError):
    pass


class ProviderError(LREError):
    pass


class ProviderUnavailableError(ProviderError):
    pass


class ProviderAuthenticationError(ProviderError):
    pass


class ProviderTimeoutError(ProviderError):
    pass


class ProviderRateLimitError(ProviderError):
    pass


class ProviderResponseError(ProviderError):
    pass


class ProviderFallbackError(ProviderError):
    pass


class ModelRoutingError(LREError):
    pass
