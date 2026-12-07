"""speeddraw_bot: pemain otomatis untuk game Speed Draw (HTML)."""
from .levels import LEVELS, get_level
from .reference import get_reference, builtin_icon
from .planner import make_plan, Plan

__all__ = ["LEVELS", "get_level", "get_reference", "builtin_icon", "make_plan", "Plan"]
__version__ = "0.1.0"
