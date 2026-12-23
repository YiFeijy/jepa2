"""运行隔离、快照冻结、父产物校验、原子完成标记与可恢复检查点管理。

遵循 AGENTS.md 与 E014 第 2.2 / 2.8 节约定：
- 每次执行生成唯一 runs/<exp>/<run_id>/ 目录，不覆盖已完成结果。
- 轻量配置、代码快照、日志、指标与指针留在 data2；大体积计划、权重、缓存、逐行预测落盘至 data3。
- 只有含原子 completed.json 且指纹匹配的成功父节点才允许被下游复用。
- 恢复执行始终在全新运行目录记录父运行与恢复点，不改写父目录。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


LAB_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "AGENTS.md").is_file()),
    Path(os.environ.get("VCL_LAB_ROOT", "/home/data2/jiangyun/5_cell_virtual/6_virtual_cell_lab")),
)
DATA3_MOUNT = Path("/home/data3/jiangyun/data")
DATA3_EXP_ROOT = DATA3_MOUNT / "experiments/virtual_cell_lab"
TRACKED_PACKAGES = ("torch", "numpy", "scipy", "pandas", "pyarrow", "h5py", "pyyaml", "rdkit")


def sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_write_json(path: Path, payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    atomic_write_text(path, text)
    return sha256_file(path)


def atomic_torch_save(obj: Any, path: Path) -> str:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return sha256_file(path)


def pkg_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


def env_snapshot() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": pkg_versions(),
    }
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
    except Exception:
        info["cuda_available"] = False
    return info


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    try:
        import torch

        state["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
    except Exception:
        pass
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        import torch

        torch.set_rng_state(state["torch_cpu"])
        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda"])


def seed_everything(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s & 0xFFFFFFFF)
    try:
        import torch

        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    except Exception:
        pass


def validate_identifier(name: str, label: str = "id") -> str:
    if not name or not name.isascii():
        raise ValueError(f"invalid {label} (must be non-empty ASCII): {name!r}")
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.")
    if any(ch not in allowed for ch in name) or ".." in name or name.startswith("."):
        raise ValueError(f"invalid {label}: {name!r}")
    return name


def make_run_id(prefix: str) -> str:
    validate_identifier(prefix, "run prefix")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{prefix}_{ts}"


def allocate_artifact_dir(
    experiment: str,
    run_id: str,
    *,
    artifact_root: Path | None = None,
    min_free_gb: float = 5.0,
) -> Path:
    validate_identifier(experiment, "experiment")
    validate_identifier(run_id, "run_id")
    base = Path(artifact_root) if artifact_root is not None else DATA3_EXP_ROOT
    if artifact_root is None:
        if not DATA3_MOUNT.is_dir():
            raise RuntimeError(f"data3 mount unavailable: {DATA3_MOUNT}; refusing to write large files to data2")
        free_gb = shutil.disk_usage(DATA3_MOUNT).free / 1e9
        if free_gb < min_free_gb:
            raise RuntimeError(f"insufficient space on data3: {free_gb:.2f} GB < {min_free_gb:.2f} GB")
    else:
        base.mkdir(parents=True, exist_ok=True)
    out = base / experiment / run_id
    if out.exists():
        raise FileExistsError(f"refusing to reuse existing artifact dir: {out}")
    out.mkdir(parents=True, exist_ok=False)
    return out


@dataclass
class RunContext:
    """一次隔离运行的全部路径、元数据、指纹与检查点辅助。"""

    experiment: str
    run_id: str
    stage: str
    run_dir: Path
    artifact_dir: Path
    config: dict[str, Any]
    code_hashes: dict[str, str]
    parent_runs: dict[str, dict[str, Any]]
    start_time: float

    @property
    def checkpoint_path(self) -> Path:
        return self.artifact_dir / "checkpoint.pt"

    @property
    def latest_state_path(self) -> Path:
        return self.artifact_dir / "resume_state.pt"

    def write_meta(self, filename: str, payload: Any) -> str:
        return atomic_write_json(self.run_dir / filename, payload)

    def write_artifact_json(self, filename: str, payload: Any) -> str:
        return atomic_write_json(self.artifact_dir / filename, payload)

    def save_checkpoint(self, state: dict[str, Any], filename: str = "checkpoint.pt") -> dict[str, Any]:
        path = self.artifact_dir / filename
        digest = atomic_torch_save(state, path)
        return {"path": str(path), "sha256": digest, "bytes": int(path.stat().st_size)}

    def save_resume_state(self, state: dict[str, Any]) -> dict[str, Any]:
        enriched = dict(state)
        enriched["rng_state"] = capture_rng_state()
        enriched["run_id"] = self.run_id
        enriched["stage"] = self.stage
        enriched["experiment"] = self.experiment
        enriched["config_sha256"] = sha256_json(self.config)
        enriched["code_sha256"] = sha256_json(self.code_hashes)
        return self.save_checkpoint(enriched, filename="resume_state.pt")

    def mark_completed(self, summary: dict[str, Any], artifacts: dict[str, Any] | None = None) -> dict[str, Any]:
        elapsed = round(time.time() - self.start_time, 3)
        outputs = {
            p.name: sha256_file(p)
            for p in sorted(self.run_dir.iterdir())
            if p.is_file() and p.name not in ("status.json", "completed.json")
        }
        payload = {
            "experiment": self.experiment,
            "run_id": self.run_id,
            "stage": self.stage,
            "completed": True,
            "elapsed_seconds": elapsed,
            "run_dir": str(self.run_dir),
            "artifact_dir": str(self.artifact_dir),
            "config_sha256": sha256_json(self.config),
            "code_sha256": sha256_json(self.code_hashes),
            "code_hashes": self.code_hashes,
            "parent_runs": self.parent_runs,
            "artifacts": artifacts or {},
            "outputs": outputs,
            "summary": summary,
        }
        atomic_write_json(self.run_dir / "completed.json", payload)
        return payload

    def mark_status(self, *, exit_code: int, error: str | None = None) -> dict[str, Any]:
        payload = {
            "experiment": self.experiment,
            "run_id": self.run_id,
            "stage": self.stage,
            "exit_code": int(exit_code),
            "completed": (self.run_dir / "completed.json").is_file(),
            "elapsed_seconds": round(time.time() - self.start_time, 3),
            "artifact_dir": str(self.artifact_dir),
            "error": error,
        }
        atomic_write_json(self.run_dir / "status.json", payload)
        return payload


def create_run(
    experiment: str,
    stage: str,
    config: dict[str, Any],
    *,
    prefix: str | None = None,
    snapshot_files: Sequence[Path] = (),
    inherited_code_hashes: dict[str, str] | None = None,
    parent_runs: dict[str, dict[str, Any]] | None = None,
    runs_root: Path | None = None,
    artifact_root: Path | None = None,
    min_free_gb: float = 5.0,
) -> RunContext:
    """创建隔离运行目录与对应 data3 产物目录，冻结代码与解析后配置。"""
    validate_identifier(experiment, "experiment")
    validate_identifier(stage, "stage")
    run_id = make_run_id(prefix or stage)
    r_root = Path(runs_root) if runs_root is not None else (LAB_ROOT / "runs")
    run_dir = r_root / experiment / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    artifact_dir = allocate_artifact_dir(
        experiment, run_id, artifact_root=artifact_root, min_free_gb=min_free_gb
    )

    snap_dir = run_dir / "snapshot"
    snap_dir.mkdir()
    code_hashes: dict[str, str] = dict(inherited_code_hashes or {})
    for src in snapshot_files:
        sp = Path(src).resolve()
        if not sp.is_file():
            raise FileNotFoundError(f"missing snapshot file: {sp}")
        rel_name = sp.name
        if rel_name in code_hashes:
            rel_name = f"{sp.parent.name}__{sp.name}"
        dst = snap_dir / rel_name
        shutil.copy2(sp, dst)
        code_hashes[rel_name] = sha256_file(dst)

    atomic_write_json(run_dir / "resolved_config.json", config)
    atomic_write_json(
        run_dir / "run_meta.json",
        {
            "experiment": experiment,
            "run_id": run_id,
            "stage": stage,
            "created_at": datetime.now().isoformat(),
            "run_dir": str(run_dir),
            "artifact_dir": str(artifact_dir),
            "env": env_snapshot(),
            "config_sha256": sha256_json(config),
            "code_sha256": sha256_json(code_hashes),
            "code_hashes": code_hashes,
            "parent_runs": parent_runs or {},
        },
    )
    return RunContext(
        experiment=experiment,
        run_id=run_id,
        stage=stage,
        run_dir=run_dir,
        artifact_dir=artifact_dir,
        config=config,
        code_hashes=code_hashes,
        parent_runs=parent_runs or {},
        start_time=time.time(),
    )


def _checked_origin(directory: Path, meta: dict[str, Any]) -> str:
    """子作业继承整次运行的用途。兼容旧目录，防止独立的阶段名掩盖试跑。"""
    config = json.loads((directory / "resolved_config.json").read_text())
    if sha256_json(config) != meta.get("config_sha256"):
        raise ValueError(f"parent config checksum mismatch: {directory}")
    return str(config.get("stage", meta["stage"]))


def verify_completed_parent(
    parent_run_dir: Path | str,
    *,
    expected_stage: str | None = None,
    expected_config_keys: dict[str, Any] | None = None,
    expected_plan_sha256: str | None = None,
    expected_release_sha256: str | None = None,
    forbid_stages: Iterable[str] = ("smoke", "pilot"),
    allow_smoke_parent: bool = False,
) -> dict[str, Any]:
    """校验父运行已完成、产物存在且哈希与关键指纹严格匹配。"""
    pdir = Path(parent_run_dir).resolve()
    comp_path = pdir / "completed.json"
    if not comp_path.is_file():
        raise RuntimeError(f"parent run is incomplete (missing completed.json): {pdir}")
    comp = json.loads(comp_path.read_text())
    if not comp.get("completed", False):
        raise RuntimeError(f"parent run marked not completed: {pdir}")

    p_stage = str(comp.get("stage", ""))
    origin = _checked_origin(pdir, comp)
    if not allow_smoke_parent and {origin, p_stage}.intersection(forbid_stages):
        raise ValueError(f"refusing to use non-formal parent stage '{origin}/{p_stage}': {pdir}")
    if expected_stage is not None and p_stage != expected_stage:
        raise ValueError(f"parent stage mismatch: expected '{expected_stage}', got '{p_stage}' ({pdir})")

    # 校验父运行记录的全部产物 SHA-256
    for name, info in comp.get("artifacts", {}).items():
        if isinstance(info, dict) and "path" in info and "sha256" in info:
            ap = Path(info["path"])
            if not ap.is_file():
                raise FileNotFoundError(f"missing parent artifact '{name}': {ap}")
            got = sha256_file(ap)
            if got != info["sha256"]:
                raise ValueError(f"parent artifact '{name}' checksum mismatch: {ap}")

    summary = comp.get("summary", {})
    if expected_plan_sha256 is not None:
        got_plan = summary.get("plan_sha256")
        if got_plan != expected_plan_sha256:
            raise ValueError(f"parent plan_sha256 mismatch: expected {expected_plan_sha256}, got {got_plan}")
    if expected_release_sha256 is not None:
        got_rel = summary.get("release_manifest_sha256")
        if got_rel != expected_release_sha256:
            raise ValueError(f"parent release_manifest_sha256 mismatch: expected {expected_release_sha256}, got {got_rel}")
    if expected_config_keys:
        cfg_path = pdir / "resolved_config.json"
        pcfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
        for k, v in expected_config_keys.items():
            if pcfg.get(k) != v:
                raise ValueError(f"parent config mismatch for '{k}': expected {v!r}, got {pcfg.get(k)!r}")
    return comp


def load_resume_checkpoint(
    parent_run_dir: Path | str,
    *,
    expected_stage: str,
    expected_plan_sha256: str | None = None,
    expected_fold: int | None = None,
    expected_budget: str | None = None,
    expected_variant: str | None = None,
    expected_config_sha256: str | None = None,
    expected_code_sha256: str | None = None,
    allow_smoke_resume: bool = False,
) -> dict[str, Any]:
    """加载未完成（或需续训）父运行的检查点，严检阶段、计划、折与组指纹。"""
    import torch

    pdir = Path(parent_run_dir).resolve()
    meta_path = pdir / "run_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing run_meta.json in resume parent: {pdir}")
    meta = json.loads(meta_path.read_text())
    origin = _checked_origin(pdir, meta)
    if origin in ("pilot", "smoke") and not (origin == "smoke" and allow_smoke_resume):
        raise ValueError(f"refusing non-formal resume: {origin}")
    if meta.get("stage") != expected_stage:
        raise ValueError(f"resume stage mismatch: expected {expected_stage}, got {meta.get('stage')}")
    state_path = Path(meta["artifact_dir"]) / "resume_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"missing resume_state.pt in resume parent: {state_path}")
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    for field, expected in (("config_sha256", expected_config_sha256), ("code_sha256", expected_code_sha256),
                            ("run_id", meta["run_id"])):
        if state.get(field) != meta.get(field) or (expected is not None and state.get(field) != expected):
            raise ValueError(f"resume {field} mismatch")
    if state.get("stage") != expected_stage:
        raise ValueError(f"checkpoint stage mismatch: {state.get('stage')} != {expected_stage}")
    if expected_plan_sha256 is not None and state.get("plan_sha256") != expected_plan_sha256:
        raise ValueError(f"resume plan_sha256 mismatch: {state.get('plan_sha256')} != {expected_plan_sha256}")
    if expected_fold is not None and state.get("fold") != expected_fold:
        raise ValueError(f"resume fold mismatch: {state.get('fold')} != {expected_fold}")
    if expected_budget is not None and state.get("budget") != expected_budget:
        raise ValueError(f"resume budget mismatch: {state.get('budget')} != {expected_budget}")
    if expected_variant is not None and state.get("variant") != expected_variant:
        raise ValueError(f"resume variant mismatch: {state.get('variant')} != {expected_variant}")
    return state
