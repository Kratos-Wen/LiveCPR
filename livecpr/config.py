"""Configuration: where the data lives and how a run is scored.

Values are read from a YAML file and can be overridden on the command line. The dataset location
may also be given by the environment variable ``LIVECPR_DATA``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional


@dataclass
class Config:
    """Settings shared by the commands.

    Attributes:
        data_root: Directory of the downloaded dataset.
        egoexo_root: Directory of the Ego-Exo4D release; needed for Ego-Exo4D video and speech.
        source: ``all``, ``hospital``, ``egoexo4d`` or ``public``.
        standard: Standard under which mistakes are scored.
        window: Response window W in seconds.
    """

    data_root: str = "LiveCPR"
    egoexo_root: Optional[str] = None
    source: str = "all"
    standard: str = "consensus"
    window: float = 10.0

    @classmethod
    def load(cls, path: Optional[str | Path] = None, **overrides) -> "Config":
        """Read a YAML file, then apply the environment and any explicit overrides that are not ``None``."""
        values = {}
        if path is not None:
            import yaml

            with open(path, encoding="utf-8") as f:
                values.update(yaml.safe_load(f) or {})
        if os.environ.get("LIVECPR_DATA"):
            values["data_root"] = os.environ["LIVECPR_DATA"]
        values.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
        return cls(**values)
