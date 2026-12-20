"""blockfdr-lab: exact simulation of online k-boundary FDR (BLOCK)."""
from .core import *  # noqa: F401,F403
from . import core as _core

__all__ = [name for name in dir(_core) if not name.startswith("_")]
__version__ = "0.1.0"
