"""Compatibility import for the original PTX tuning entry point."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from build_loop.tuning import tune
