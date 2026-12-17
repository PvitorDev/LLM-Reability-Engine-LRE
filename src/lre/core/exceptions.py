class LREError(Exception):
    pass


class ConfigurationError(LREError):
    pass


class ProviderError(LREError):
    pass


class ProviderUnavailableError(ProviderError):
    pass
