"""Episode recording + dataset-writer abstraction.

Designed so a future LeRobot exporter is a drop-in: ``EpisodeRecorder`` collects
per-frame named-array dicts (from ``Observation.to_feature_dict()`` plus the
action), and ``DatasetWriter`` is the pluggable sink. ``LocalNpzWriter`` is the
default; ``LeRobotDatasetWriter`` is the intended future implementation.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class EpisodeRecorder:
    """Accumulates per-frame feature dicts for one episode."""

    def __init__(self, task: str = "diffeomorphic_ds"):
        self.task = task
        self._frames: list[dict] = []

    def add(self, observation, action=None, extra: dict | None = None) -> None:
        frame = observation.to_feature_dict()
        if action is not None:
            frame["action"] = np.asarray(action.velocity)
            frame["action.space"] = action.space
        if extra:
            frame.update(extra)
        self._frames.append(frame)

    def __len__(self) -> int:
        return len(self._frames)

    def build_episode(self) -> dict:
        """Stack frames into arrays keyed by feature name (+ frame_index).

        Uses the union of keys across frames; a key missing from a frame (e.g.
        ``action`` on the initial reset frame) is zero-filled for array features.
        """
        if not self._frames:
            return {"task": self.task, "length": 0, "features": {}}
        keys = {k for frame in self._frames for k in frame}
        features: dict = {}
        for key in keys:
            sample = next(f[key] for f in self._frames if key in f)
            if isinstance(sample, np.ndarray):
                zero = np.zeros_like(sample)
                values = [f[key] if key in f else zero for f in self._frames]
                features[key] = np.stack(values)
            else:
                values = [f[key] if key in f else None for f in self._frames]
                features[key] = np.asarray(values, dtype=object)
        features["frame_index"] = np.arange(len(self._frames))
        return {"task": self.task, "length": len(self._frames), "features": features}

    def clear(self) -> None:
        self._frames = []


class DatasetWriter(ABC):
    """Sink for recorded episodes. Implement ``write_episode`` for new backends."""

    @abstractmethod
    def write_episode(self, episode: dict, episode_index: int) -> None: ...

    def close(self) -> None:  # optional override
        return None


class NullDatasetWriter(DatasetWriter):
    def write_episode(self, episode: dict, episode_index: int) -> None:
        return None


class LocalNpzWriter(DatasetWriter):
    """Default backend: one compressed .npz per episode."""

    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_episode(self, episode: dict, episode_index: int) -> None:
        path = self.output_dir / f"episode_{episode_index:04d}.npz"
        features = episode["features"]
        np.savez_compressed(path, task=episode["task"], length=episode["length"], **features)
        return path


def make_writer(record_format: str, output_dir: str | Path) -> DatasetWriter:
    """Factory. Add ``"lerobot"`` here once a LeRobotDatasetWriter exists."""
    fmt = (record_format or "npz").lower()
    if fmt in ("none", "null"):
        return NullDatasetWriter()
    if fmt == "npz":
        return LocalNpzWriter(output_dir)
    if fmt == "lerobot":
        raise NotImplementedError(
            "LeRobot writer not implemented yet. Implement a LeRobotDatasetWriter "
            "subclass of DatasetWriter and wire it here; EpisodeRecorder frames are "
            "already in 'observation.*' / 'action' feature form."
        )
    raise ValueError(f"Unknown record format: {record_format!r}")
