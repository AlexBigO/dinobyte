"""dinobyte module"""

import importlib.metadata as _metadata

from dinobyte.data_handler import DataHandler
from dinobyte.model_handler import ModelHandler

__all__ = ["DataHandler", "ModelHandler"]

try:
    __version__ = _metadata.version("dinobyte")
except _metadata.PackageNotFoundError:  # pragma: no cover - package not installed
    __version__ = "0.0.0"
