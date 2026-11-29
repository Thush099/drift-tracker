from dataclasses import dataclass, fields
import json
import math
from pathlib import Path
from typing import Any, Mapping


@dataclass
class DriftTrackerConfig:
    """Configuration thresholds for batch ML drift and data quality monitoring."""

    psi_warn: float = 0.1
    psi_alert: float = 0.25
    js_warn: float = 0.05
    js_alert: float = 0.15
    ks_alpha: float = 0.05
    null_delta_warn: float = 0.02
    null_delta_alert: float = 0.05
    out_of_range_warn: float = 0.01
    out_of_range_alert: float = 0.05
    n_bins: int = 10
    psi_eps: float = 1e-6
    js_eps: float = 1e-8

    def __post_init__(self) -> None:
        for name, value in (
            ("psi_warn", self.psi_warn),
            ("psi_alert", self.psi_alert),
            ("js_warn", self.js_warn),
            ("js_alert", self.js_alert),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.psi_warn >= self.psi_alert:
            raise ValueError("psi_warn must be less than psi_alert")
        if self.js_warn >= self.js_alert:
            raise ValueError("js_warn must be less than js_alert")

        if not math.isfinite(self.ks_alpha) or not 0.0 < self.ks_alpha < 1.0:
            raise ValueError("ks_alpha must be in (0, 1)")

        for name, value in (
            ("null_delta_warn", self.null_delta_warn),
            ("null_delta_alert", self.null_delta_alert),
            ("out_of_range_warn", self.out_of_range_warn),
            ("out_of_range_alert", self.out_of_range_alert),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")

        if self.null_delta_warn >= self.null_delta_alert:
            raise ValueError("null_delta_warn must be less than null_delta_alert")
        if self.out_of_range_warn >= self.out_of_range_alert:
            raise ValueError("out_of_range_warn must be less than out_of_range_alert")
        if self.n_bins < 2:
            raise ValueError("n_bins must be >= 2")
        for name, value in (("psi_eps", self.psi_eps), ("js_eps", self.js_eps)):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DriftTrackerConfig":
        """Build a config from a mapping of threshold overrides.

        Unknown keys and non-numeric values are rejected so a typo cannot
        silently leave a threshold at its default. Keys that are omitted keep
        their default, so callers only specify the thresholds they want to
        change.
        """
        if not isinstance(data, Mapping):
            raise ValueError(
                "config must be a JSON object mapping threshold names to numbers"
            )
        allowed = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"unknown config key(s): {', '.join(unknown)}")
        for key, value in data.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"config value for {key!r} must be a number; got {value!r}"
                )
        return cls(**dict(data))

    @classmethod
    def from_json_file(cls, path: str | Path) -> "DriftTrackerConfig":
        """Load threshold overrides from a JSON file (see ``from_dict``)."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
