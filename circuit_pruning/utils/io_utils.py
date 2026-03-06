"""I/O helpers for JSON, YAML, and numpy persistence."""
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import yaml


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create directory tree if it doesn't exist and return Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: Union[str, Path], indent: int = 2) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent)


def load_json(path: Union[str, Path]) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def save_numpy(arr: np.ndarray, path: Union[str, Path]) -> None:
    ensure_dir(Path(path).parent)
    np.save(path, arr)


def load_numpy(path: Union[str, Path]) -> np.ndarray:
    return np.load(path)


def load_yaml(path: Union[str, Path]) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_yaml(obj: Any, path: Union[str, Path]) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w") as f:
        yaml.dump(obj, f, default_flow_style=False)


def load_config(config_path: Union[str, Path]) -> Dict:
    """Load a YAML config file and return as dict."""
    return load_yaml(config_path)


def head_list_to_serializable(heads: List) -> List[Dict]:
    """Convert list of (layer, head) tuples to JSON-serializable format."""
    return [{"layer": int(l), "head": int(h)} for l, h in heads]


def head_list_from_serializable(data: List[Dict]) -> List:
    """Restore list of (layer, head) tuples from JSON format."""
    return [(d["layer"], d["head"]) for d in data]
