"""
Loads all settings from configs/config.yaml into one `CONFIG` object.

Why have this file at all?
    Settings like "chunk size = 1000" or the model name are used in many places.
    We keep the *values* in configs/config.yaml (easy to edit) and use this file
    to read them once into a `CONFIG` object. Everywhere else in the code we just
    write `from .config import CONFIG` and then `CONFIG.chunk_size`, etc.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Load a local .env file (if there is one) so secrets like the Gemini API key
# become readable via os.getenv(...). Secrets go in .env, NOT in the yaml file.
load_dotenv()

# The project root folder. This file lives at src/rag/config.py,
# so going up two parents (config.py -> rag -> src -> ROOT) lands us
# at the top of the project.
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = REPO_ROOT / "configs" / "config.yaml"


@dataclass
class Config:
    """A simple container holding every setting, so we can write CONFIG.chunk_size."""

    # --- values that come from configs/config.yaml ---
    chunk_size: int
    chunk_overlap: int
    embed_model: str
    collection_name: str
    top_k: int
    llm_model: str

    # --- folder paths, built from the project root (not stored in the yaml) ---
    data_dir: Path
    papers_dir: Path
    metadata_path: Path
    chroma_dir: Path


def load_config() -> Config:
    """Read config.yaml and return a filled-in Config object."""
    # yaml.safe_load reads the file and gives us back a normal Python dictionary.
    with open(CONFIG_FILE) as f:
        settings = yaml.safe_load(f)

    data_dir = REPO_ROOT / "data"
    return Config(
        chunk_size=settings["chunk_size"],
        chunk_overlap=settings["chunk_overlap"],
        embed_model=settings["embed_model"],
        collection_name=settings["collection_name"],
        top_k=settings["top_k"],
        llm_model=settings["llm_model"],
        data_dir=data_dir,
        papers_dir=data_dir / "papers",
        metadata_path=data_dir / "metadata.json",
        chroma_dir=data_dir / "chroma",
    )


# Built once when the program first imports this module, then shared everywhere.
CONFIG = load_config()
