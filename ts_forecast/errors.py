"""Typed errors for the forecasting platform."""
class ForecastError(Exception):
    """Base error."""
class ValidationError(ForecastError, ValueError):
    """Invalid input data or configuration."""
class InsufficientDataError(ForecastError, ValueError):
    """Not enough observations for the requested operation."""
class ModelError(ForecastError, RuntimeError):
    """A model could not be fitted or used for prediction."""
class PersistenceError(ForecastError, OSError):
    """Reading or writing persisted data failed."""
