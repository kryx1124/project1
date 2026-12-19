"""Errors that must stop new orders (fail safe). Never caught silently."""


class TradePlatError(Exception):
    """Base error."""


class ConfigError(TradePlatError):
    """Config is invalid or unsafe."""


class DataError(TradePlatError):
    """Market data is missing, stale or inconsistent."""


class DataGapError(DataError):
    """Expected bars are missing."""


class LookAheadError(TradePlatError):
    """Something tried to read data from the future."""


class BrokerError(TradePlatError):
    """Broker API failed or returned something unexpected."""


class ReconcileError(TradePlatError):
    """Our positions don't match the broker's."""
