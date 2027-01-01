"""Make the package ``src`` of this example importable."""

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Without the extra "gemini", the tests are left out instead of failing.
if importlib.util.find_spec("langchain_google_genai") is None:
    collect_ignore_glob = ["test_*.py"]
