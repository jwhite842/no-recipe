"""Training backend abstraction layer.

Supports pluggable backends behind a common protocol.
"""

from .base import TrainingBackend, TrainResult

__all__ = ["TrainingBackend", "TrainResult"]
