# utils/helpers.py

from pathlib import Path
import os
import random
import numpy as np

def get_project_root() -> Path:
    """Return the project root (folder containing this file's parent)."""
    return Path(__file__).resolve().parents[1]

def get_data_paths():
    root = get_project_root()
    data_dir = root / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    outputs_dir = root / "outputs"
    return data_dir, raw_dir, processed_dir, outputs_dir

def ensure_dir(path: Path) -> None:
    """Create directory if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)

def set_seed(seed: int = 42) -> None:
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
