"""
pytest configuration to ensure swarmethics module is importable.

Adds src/ directory to sys.path so pytest can import swarmethics
without requiring PYTHONPATH=src environment variable.
"""
import sys
from pathlib import Path

# Add src/ directory to Python path for imports
repo_root = Path(__file__).parent.parent
src_path = repo_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))
