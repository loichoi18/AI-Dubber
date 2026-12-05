"""Checkpoint manager: per-stage artifacts with hash-based invalidation.

A stage re-runs only if its status is not `completed`, its input hash changed,
or its config-section hash changed. That is what makes "if translation fails,
do not rerun ASR" fall out for free — and what makes editing speakers.json by
hand invalidate translation onward while leaving ASR untouched.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from app.core.errors import CheckpointError
from app.core.models import utcnow
from app.utils.hashing import hash_file, hash_obj

T = TypeVar("T", bound=BaseModel)


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StageRecord:
    stage_id: str
    status: StageStatus = StageStatus.PENDING
    input_hash: str = ""
    config_hash: str = ""
    artifact: str | None = None
    completed_at: str | None = None
    duration_s: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "status": self.status.value,
            "input_hash": self.input_hash,
            "config_hash": self.config_hash,
            "artifact": self.artifact,
            "completed_at": self.completed_at,
            "duration_s": round(self.duration_s, 3),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StageRecord":
        return cls(
            stage_id=d["stage_id"],
            status=StageStatus(d.get("status", "pending")),
            input_hash=d.get("input_hash", ""),
            config_hash=d.get("config_hash", ""),
            artifact=d.get("artifact"),
            completed_at=d.get("completed_at"),
            duration_s=d.get("duration_s", 0.0),
            error=d.get("error"),
        )


class CheckpointManager:
    def __init__(self, work_dir: Path | str, job_id: str) -> None:
        self.job_id = job_id
        self.root = Path(work_dir) / job_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "job_state.json"
        self.stages: dict[str, StageRecord] = {}
        self.forced: set[str] = set()
        self._load_state()

    # ── directories ──
    def dir(self, name: str) -> Path:
        p = self.root / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def path(self, name: str) -> Path:
        return self.root / name

    # ── state ──
    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.stages = {k: StageRecord.from_dict(v)
                           for k, v in data.get("stages", {}).items()}
        except (OSError, json.JSONDecodeError, KeyError) as e:
            raise CheckpointError(
                f"job state at {self.state_path} is unreadable: {e}",
                stage="checkpoint",
                action="Delete the job directory to start fresh, or fix the JSON.",
            ) from e

    def save_state(self) -> None:
        payload = {
            "job_id": self.job_id,
            "updated_at": utcnow(),
            "stages": {k: v.to_dict() for k, v in self.stages.items()},
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)      # atomic — survives a crash mid-write

    # ── invalidation ──
    def force(self, *stage_ids: str) -> None:
        """Mark stages for re-run. Downstream stages invalidate naturally via
        input hashing, so only the named stage needs forcing."""
        self.forced.update(stage_ids)

    def should_run(self, stage_id: str, input_hash: str, config_hash: str) -> bool:
        if stage_id in self.forced:
            return True
        rec = self.stages.get(stage_id)
        if rec is None or rec.status != StageStatus.COMPLETED:
            return True
        if rec.input_hash != input_hash or rec.config_hash != config_hash:
            return True
        if rec.artifact and not (self.root / rec.artifact).exists():
            return True                    # artifact deleted out from under us
        return False

    def record(self, stage_id: str, *, input_hash: str, config_hash: str,
               artifact: str | None, duration_s: float,
               status: StageStatus = StageStatus.COMPLETED,
               error: str | None = None) -> None:
        self.stages[stage_id] = StageRecord(
            stage_id=stage_id, status=status, input_hash=input_hash,
            config_hash=config_hash, artifact=artifact,
            completed_at=utcnow(), duration_s=duration_s, error=error,
        )
        self.save_state()

    def mark_failed(self, stage_id: str, error: str) -> None:
        rec = self.stages.get(stage_id) or StageRecord(stage_id=stage_id)
        rec.status = StageStatus.FAILED
        rec.error = error[:2000]
        self.stages[stage_id] = rec
        self.save_state()

    # ── artifacts ──
    def save_model(self, name: str, model: BaseModel) -> Path:
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(
            model.model_dump_json(indent=2, exclude_none=False),
            encoding="utf-8",
        )
        tmp.replace(p)
        return p

    def load_model(self, name: str, cls: type[T]) -> T:
        p = self.root / name
        if not p.exists():
            raise CheckpointError(
                f"checkpoint {name} is missing",
                stage="checkpoint",
                action=f"Re-run the stage that produces it, e.g. --force-stage.",
            )
        try:
            return cls.model_validate_json(p.read_text(encoding="utf-8"))
        except Exception as e:
            raise CheckpointError(
                f"checkpoint {name} does not match the current schema: {e}",
                stage="checkpoint",
                action=("The schema changed since this job ran. Delete the job "
                        "directory and start again."),
            ) from e

    def exists(self, name: str) -> bool:
        return (self.root / name).exists()

    # ── hashing helpers ──
    @staticmethod
    def hash_config(section: Any) -> str:
        if isinstance(section, BaseModel):
            return hash_obj(section.model_dump())
        return hash_obj(section)

    @staticmethod
    def hash_inputs(*items: Any) -> str:
        parts: list[str] = []
        for it in items:
            if isinstance(it, Path):
                parts.append(hash_file(it) if it.exists() else f"missing:{it.name}")
            elif isinstance(it, BaseModel):
                parts.append(hash_obj(it.model_dump()))
            else:
                parts.append(hash_obj(it))
        return hash_obj(parts)

    # ── cleanup ──
    def cleanup(self, keep_output: bool = True) -> None:
        for child in self.root.iterdir():
            if keep_output and child.name.startswith("output"):
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except OSError:
                    pass

    def status_table(self) -> list[dict[str, Any]]:
        return [self.stages[k].to_dict() for k in sorted(self.stages)]
