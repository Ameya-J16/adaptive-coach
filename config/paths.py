"""Where AdaptiveCoach keeps its files: always inside the project folder,
whatever directory it is launched from, so it never writes into (or reads
from) another project's ./data."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROFILES_DIR = DATA_DIR / "profiles"
