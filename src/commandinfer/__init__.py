"""CommandInfer: cloud GPU inference orchestration for open-weight LLMs."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("commandinfer")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0+unknown"

DEFAULT_USER_AGENT = f"CommandInfer/{__version__}"

__all__ = ["DEFAULT_USER_AGENT", "__version__"]
