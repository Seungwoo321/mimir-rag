class MimirError(Exception):
    pass


class ConfigurationError(MimirError):
    pass


class DocumentError(MimirError):
    pass


class ProviderError(MimirError):
    pass


class StoreError(MimirError):
    pass


class EmbeddingSpaceError(StoreError):
    pass


class GroundingError(MimirError):
    pass
