"""第三阶段数据集首版（stage3_v1）只读读取接口、白化变换、划分工具与批组装器。

遵循 data.md 第十一至十五节与 AGENTS.md 约定：
- 预测端仅读取白名单允许字段（chem.npy 前 3,072 维原始指纹、规范细胞 ModelID、查询剂量/时间/终点及显式可见上下文）。
- 预测输入、目标真值与审计元数据严格分离；预测路径不触发目标读取。
- 原始矩阵仅保存引用指针，不为每种掩码复制表达矩阵。
- 区分实际测过（measured）、允许可见（visible）、参与评分（score）与批填充（pad）四种布尔标记。
"""
from __future__ import annotations

import decimal
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import h5py
import numpy as np
import pandas as pd


ALLOWED_PREDICTION_INPUT_KEYS = frozenset({
    "task",
    "source",
    "cell_id",
    "chem_fp",
    "query_doses_uM",
    "query_log10_doses",
    "query_time_h",
    "query_endpoints",
    "context_doses_uM",
    "context_log10_doses",
    "context_time_h",
    "context_endpoints",
    "context_obs",
    "context_valid_mask",
    "context_mode",
    "representation",
})

FORBIDDEN_INPUT_SUBSTRINGS = (
    "drug_name",
    "pert_iname",
    "pert_id",
    "drug_idx",
    "inchikey",
    "group_id",
    "bead_batch",
    "library_id",
    "plate",
    "well",
    "matrix_row",
    "post_row",
    "n_ctrl",
    "n_bio",
    "n24",
    "qc",
    "mask_id",
    "target_missing",
    "target_valid",
)

HMS_FIXED_DOSE_DECS = ("0.04", "0.12", "0.37", "1.11", "3.33", "10")
HMS_FIXED_DOSES_UM = np.array([0.04, 0.12, 0.37, 1.11, 3.33, 10.0], dtype=np.float32)
MASK_POS_NAMES = ("low_boundary", "interior", "high_boundary")
SENTINEL_MISSING = -666.0


def sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}|{a.shape}|".encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


def hash_rank_order(items: Iterable[Any], seed: int, purpose: str) -> list[str]:
    """按 SHA-256('seed|purpose|id') 十六进制升序排列唯一 ID，同值按原 ID 升序。"""
    unique = sorted({str(x) for x in items})
    keyed = [
        (hashlib.sha256(f"{seed}|{purpose}|{item}".encode("utf-8")).hexdigest(), item)
        for item in unique
    ]
    keyed.sort()
    return [item for _, item in keyed]


def canonical_dose_dec(val: float | str) -> str:
    """规范化十进制剂量字符串，不按小数位近似合并。"""
    d = decimal.Decimal(str(val)).normalize()
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def find_near_duplicate_groups(
    sorted_doses: Sequence[float] | np.ndarray,
    ratio_threshold: float = 1.01,
) -> list[list[int]]:
    """将已升序排列的正浓度中相邻比值 < ratio_threshold 的未决近邻连成同一遮蔽组。"""
    d = np.asarray(sorted_doses, dtype=np.float64)
    if d.ndim != 1:
        raise ValueError("sorted_doses must be 1D")
    if len(d) == 0:
        return []
    if not np.isfinite(d).all() or np.any(d <= 0.0):
        raise ValueError("doses must be finite and strictly positive")
    if np.any(np.diff(d) < 0.0):
        raise ValueError("doses must be sorted in ascending order")
    groups: list[list[int]] = [[0]]
    for i in range(1, len(d)):
        if d[i] / d[i - 1] < ratio_threshold:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def has_unresolved_near_duplicates(
    sorted_doses: Sequence[float] | np.ndarray,
    ratio_threshold: float = 1.01,
) -> bool:
    groups = find_near_duplicate_groups(sorted_doses, ratio_threshold=ratio_threshold)
    return any(len(g) > 1 for g in groups)


def enumerate_b_masks(n_doses: int) -> list[tuple[int, int, str]]:
    """首版 B 任务遮蔽枚举：3–5 档遮 1 档，>=6 档遮连续 2 档，区分边界与内部。"""
    if n_doses < 3:
        return []
    width = 1 if n_doses <= 5 else 2
    out: list[tuple[int, int, str]] = []
    max_start = n_doses - width
    for start in range(max_start + 1):
        if start == 0:
            pos = "low_boundary"
        elif start == max_start:
            pos = "high_boundary"
        else:
            pos = "interior"
        out.append((start, width, pos))
    return out


def validate_finite_expression(arr: np.ndarray, label: str = "expression") -> None:
    a = np.asarray(arr)
    if not np.isfinite(a).all():
        raise ValueError(f"{label} contains non-finite values")
    if np.any(a == SENTINEL_MISSING):
        raise ValueError(f"{label} contains missing sentinel -666")


@dataclass(frozen=True)
class WhiteningTransform:
    """冻结的双精度 Ledoit-Wolf 对称逆平方根白化变换，携带完整来源与隔离审计信息。"""

    transform_id: str
    source: str
    available: bool
    reason: str
    mask_bits: int
    genes_entrez: np.ndarray
    genes_sha256: str
    n_ctrl: int
    n_pools: int
    dof: int
    alpha_lw: float | None
    mu_lw: float | None
    min_eig: float | None
    max_eig: float | None
    min_shrunk_eig: float | None
    inv_max_err: float | None
    rna_plates: frozenset[str]
    det_plates: frozenset[str]
    ctrl_rna_ids: frozenset[int]
    W: np.ndarray | None
    W_inv: np.ndarray | None
    w_sha256: str | None

    def check_gene_order(self, genes_entrez: Sequence[int] | np.ndarray) -> None:
        g = np.asarray(genes_entrez, dtype=np.int64)
        if g.shape != self.genes_entrez.shape or not np.array_equal(g, self.genes_entrez):
            raise ValueError(f"gene order mismatch for whitener {self.transform_id}")

    def check_reference_disjoint(
        self,
        *,
        rna_plates: Iterable[str] = (),
        det_plates: Iterable[str] = (),
        ctrl_rna_ids: Iterable[int] = (),
    ) -> None:
        rp_hit = self.rna_plates.intersection(rna_plates)
        if rp_hit:
            raise ValueError(
                f"whitener {self.transform_id} overlaps forbidden rna_plates: {sorted(rp_hit)[:3]}"
            )
        dp_hit = self.det_plates.intersection(det_plates)
        if dp_hit:
            raise ValueError(
                f"whitener {self.transform_id} overlaps forbidden det_plates: {sorted(dp_hit)[:3]}"
            )
        rna_hit = self.ctrl_rna_ids.intersection(int(x) for x in ctrl_rna_ids)
        if rna_hit:
            raise ValueError(
                f"whitener {self.transform_id} overlaps forbidden ctrl_rna_ids: {sorted(rna_hit)[:3]}"
            )

    def apply(
        self,
        delta: np.ndarray,
        genes_entrez: Sequence[int] | np.ndarray,
        *,
        forbidden_rna_plates: Iterable[str] = (),
        forbidden_det_plates: Iterable[str] = (),
        forbidden_ctrl_rna_ids: Iterable[int] = (),
        out_dtype: np.dtype | type = np.float32,
    ) -> np.ndarray:
        if not self.available or self.W is None:
            raise RuntimeError(f"whitener {self.transform_id} unavailable: {self.reason}")
        self.check_gene_order(genes_entrez)
        self.check_reference_disjoint(
            rna_plates=forbidden_rna_plates,
            det_plates=forbidden_det_plates,
            ctrl_rna_ids=forbidden_ctrl_rna_ids,
        )
        d = np.asarray(delta, dtype=np.float64)
        validate_finite_expression(d, f"delta[{self.transform_id}]")
        if d.shape[-1] != len(self.genes_entrez):
            raise ValueError(f"expected width {len(self.genes_entrez)}, got {d.shape[-1]}")
        res = d @ self.W
        if not np.isfinite(res).all():
            raise ValueError(f"non-finite output from whitener {self.transform_id}")
        return res.astype(out_dtype, copy=False)

    def invert(
        self,
        white: np.ndarray,
        genes_entrez: Sequence[int] | np.ndarray,
        *,
        out_dtype: np.dtype | type = np.float64,
    ) -> np.ndarray:
        if not self.available or self.W_inv is None:
            raise RuntimeError(f"whitener {self.transform_id} unavailable: {self.reason}")
        self.check_gene_order(genes_entrez)
        w = np.asarray(white, dtype=np.float64)
        if not np.isfinite(w).all():
            raise ValueError(f"non-finite input to whitener.invert[{self.transform_id}]")
        res = w @ self.W_inv
        if not np.isfinite(res).all():
            raise ValueError(f"non-finite output from whitener.invert[{self.transform_id}]")
        return res.astype(out_dtype, copy=False)

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "transform_id": self.transform_id,
            "source": self.source,
            "available": self.available,
            "reason": self.reason,
            "mask_bits": int(self.mask_bits),
            "genes_sha256": self.genes_sha256,
            "n_genes": int(len(self.genes_entrez)),
            "n_ctrl": int(self.n_ctrl),
            "n_pools": int(self.n_pools),
            "dof": int(self.dof),
            "alpha_lw": self.alpha_lw,
            "mu_lw": self.mu_lw,
            "min_eig": self.min_eig,
            "max_eig": self.max_eig,
            "min_shrunk_eig": self.min_shrunk_eig,
            "inv_max_err": self.inv_max_err,
            "n_rna_plates": len(self.rna_plates),
            "n_det_plates": len(self.det_plates),
            "rna_plates": sorted(self.rna_plates),
            "det_plates": sorted(self.det_plates),
            "ctrl_rna_ids": sorted(self.ctrl_rna_ids),
            "w_sha256": self.w_sha256,
        }


def fit_lw_whitener(
    x_ctrl: np.ndarray,
    pools: Sequence[Any],
    rna_plates: Sequence[str],
    det_plates: Sequence[str],
    ctrl_rna_ids: Sequence[int],
    genes_entrez: Sequence[int] | np.ndarray,
    *,
    transform_id: str,
    source: str = "LINCS_2020_L3",
    mask_bits: int = 0,
    min_eig_floor: float = 1e-12,
    max_inv_err: float = 1e-6,
) -> WhiteningTransform:
    """参考 E003 冻结实现，在双精度下基于板内去均值 DMSO 残差拟合 Ledoit-Wolf 对称逆平方根白化。

    规则：
    - 每个参考 RNA 孔仅计一次（若传入重复 rna_id 直接报错，不默默去重掩盖调用错误）。
    - 池内不足 2 孔的池自动剔除不参与协方差。
    - 参考不足、自由度 <= 0 或数值异常时返回 available=False 与原因，绝不以单位阵或 Δ 冒充。
    """
    genes = np.asarray(genes_entrez, dtype=np.int64)
    g_sha = sha256_array(genes)
    x = np.asarray(x_ctrl, dtype=np.float64)
    n_in = len(x)
    pools_arr = np.asarray(pools)
    rp_arr = np.asarray(rna_plates, dtype=str)
    dp_arr = np.asarray(det_plates, dtype=str)
    rna_arr = np.asarray(ctrl_rna_ids, dtype=np.int64)

    def _fail(reason: str, n_c: int = 0, n_p: int = 0, dof_v: int = 0) -> WhiteningTransform:
        return WhiteningTransform(
            transform_id=transform_id,
            source=source,
            available=False,
            reason=reason,
            mask_bits=mask_bits,
            genes_entrez=genes,
            genes_sha256=g_sha,
            n_ctrl=n_c,
            n_pools=n_p,
            dof=dof_v,
            alpha_lw=None,
            mu_lw=None,
            min_eig=None,
            max_eig=None,
            min_shrunk_eig=None,
            inv_max_err=None,
            rna_plates=frozenset(),
            det_plates=frozenset(),
            ctrl_rna_ids=frozenset(),
            W=None,
            W_inv=None,
            w_sha256=None,
        )

    if x.ndim != 2 or x.shape[1] != len(genes):
        return _fail(f"invalid_shape_{x.shape}")
    if not (len(pools_arr) == len(rp_arr) == len(dp_arr) == len(rna_arr) == n_in):
        raise ValueError("metadata length mismatch in fit_lw_whitener")
    if len(np.unique(rna_arr)) != n_in:
        raise ValueError("duplicate ctrl_rna_ids passed to fit_lw_whitener; each reference RNA must appear once")
    if n_in < 2:
        return _fail("insufficient_controls", n_c=n_in)
    if not np.isfinite(x).all() or np.any(x == SENTINEL_MISSING):
        return _fail("nonfinite_or_sentinel_in_controls", n_c=n_in)

    g_codes, _ = pd.factorize(pools_arr, sort=False)
    counts = np.bincount(g_codes)
    keep = counts[g_codes] >= 2
    if not np.any(keep):
        return _fail("no_pool_with_at_least_two_controls", n_c=0, n_p=0, dof_v=0)

    xk = x[keep]
    pk = pools_arr[keep]
    rpk = rp_arr[keep]
    dpk = dp_arr[keep]
    rnak = rna_arr[keep]

    codes, _ = pd.factorize(pk, sort=False)
    n_pools = int(codes.max() + 1)
    n_ctrl = int(len(xk))
    dof = n_ctrl - n_pools
    if dof <= 0:
        return _fail("nonpositive_dof", n_c=n_ctrl, n_p=n_pools, dof_v=dof)

    means = np.zeros((n_pools, len(genes)), dtype=np.float64)
    np.add.at(means, codes, xk)
    cnt = np.bincount(codes)
    means /= cnt[:, None]
    e = xk - means[codes]

    g_dim = e.shape[1]
    s_n = (e.T @ e) / n_ctrl
    mu_n = float(np.trace(s_n) / g_dim)
    delta2 = float(np.square(s_n - mu_n * np.eye(g_dim)).sum() / g_dim)
    sq_norms = np.square(e).sum(axis=1)
    beta_bar = float((np.square(sq_norms).sum() / n_ctrl - np.square(s_n).sum()) / (n_ctrl * g_dim))
    if not (np.isfinite(delta2) and np.isfinite(beta_bar)):
        return _fail("nonfinite_lw_moments", n_c=n_ctrl, n_p=n_pools, dof_v=dof)
    alpha = float(np.clip(beta_bar / max(delta2, 1e-30), 0.0, 1.0))

    cov = (e.T @ e) / dof
    mu = float(np.trace(cov) / g_dim)
    if not (np.isfinite(cov).all() and np.isfinite(mu) and mu > 0.0):
        return _fail("degenerate_covariance", n_c=n_ctrl, n_p=n_pools, dof_v=dof)

    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 0.0)
    shrunk = (1.0 - alpha) * evals + alpha * mu
    min_shrunk = float(shrunk.min())
    if not np.isfinite(shrunk).all() or min_shrunk <= min_eig_floor:
        return _fail(f"ill_conditioned_min_shrunk_{min_shrunk:.3e}", n_c=n_ctrl, n_p=n_pools, dof_v=dof)

    inv_sqrt = 1.0 / np.sqrt(shrunk)
    sqrt_s = np.sqrt(shrunk)
    W = (evecs * inv_sqrt[None, :]) @ evecs.T
    W_inv = (evecs * sqrt_s[None, :]) @ evecs.T
    # 强制严格对称，消除末位舍入不对称
    W = 0.5 * (W + W.T)
    W_inv = 0.5 * (W_inv + W_inv.T)
    if not (np.isfinite(W).all() and np.isfinite(W_inv).all()):
        return _fail("nonfinite_whitener_matrix", n_c=n_ctrl, n_p=n_pools, dof_v=dof)

    inv_err = float(np.max(np.abs(W @ W_inv - np.eye(g_dim))))
    if not np.isfinite(inv_err) or inv_err > max_inv_err:
        return _fail(f"invertibility_error_{inv_err:.3e}", n_c=n_ctrl, n_p=n_pools, dof_v=dof)

    return WhiteningTransform(
        transform_id=transform_id,
        source=source,
        available=True,
        reason="ok",
        mask_bits=mask_bits,
        genes_entrez=genes,
        genes_sha256=g_sha,
        n_ctrl=n_ctrl,
        n_pools=n_pools,
        dof=dof,
        alpha_lw=alpha,
        mu_lw=mu,
        min_eig=float(evals[0]),
        max_eig=float(evals[-1]),
        min_shrunk_eig=min_shrunk,
        inv_max_err=inv_err,
        rna_plates=frozenset(rpk.tolist()),
        det_plates=frozenset(dpk.tolist()),
        ctrl_rna_ids=frozenset(int(v) for v in rnak.tolist()),
        W=W,
        W_inv=W_inv,
        w_sha256=sha256_array(W),
    )


def save_whiteners(
    whiteners: dict[str, WhiteningTransform],
    npz_path: Path,
    meta_path: Path,
) -> None:
    arrays: dict[str, np.ndarray] = {}
    meta_records: dict[str, Any] = {}
    genes_ref: np.ndarray | None = None
    for tid, wt in sorted(whiteners.items()):
        if genes_ref is None:
            genes_ref = wt.genes_entrez
            arrays["genes_entrez"] = genes_ref
        else:
            if not np.array_equal(genes_ref, wt.genes_entrez):
                raise ValueError(f"inconsistent gene order across whiteners: {tid}")
        meta_records[tid] = wt.to_meta_dict()
        if wt.available and wt.W is not None and wt.W_inv is not None:
            arrays[f"W__{tid}"] = wt.W.astype(np.float64, copy=False)
            arrays[f"W_inv__{tid}"] = wt.W_inv.astype(np.float64, copy=False)
    np.savez(npz_path, **arrays)
    meta_path.write_text(json.dumps(meta_records, ensure_ascii=False, indent=2) + "\n")


def load_whiteners(npz_path: Path, meta_path: Path) -> dict[str, WhiteningTransform]:
    meta_records = json.loads(meta_path.read_text())
    out: dict[str, WhiteningTransform] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        genes = np.array(z["genes_entrez"], dtype=np.int64)
        genes.flags.writeable = False
        g_sha = sha256_array(genes)
        for tid, m in meta_records.items():
            if m["genes_sha256"] != g_sha:
                raise ValueError(f"genes_sha256 mismatch in whitener {tid}")
            if m["available"]:
                W = np.array(z[f"W__{tid}"], dtype=np.float64)
                W_inv = np.array(z[f"W_inv__{tid}"], dtype=np.float64)
                if sha256_array(W) != m["w_sha256"]:
                    raise ValueError(f"w_sha256 mismatch in whitener {tid}")
                W.flags.writeable = False
                W_inv.flags.writeable = False
            else:
                W = None
                W_inv = None
            out[tid] = WhiteningTransform(
                transform_id=tid,
                source=m["source"],
                available=bool(m["available"]),
                reason=m["reason"],
                mask_bits=int(m["mask_bits"]),
                genes_entrez=genes,
                genes_sha256=g_sha,
                n_ctrl=int(m["n_ctrl"]),
                n_pools=int(m["n_pools"]),
                dof=int(m["dof"]),
                alpha_lw=m["alpha_lw"],
                mu_lw=m["mu_lw"],
                min_eig=m["min_eig"],
                max_eig=m["max_eig"],
                min_shrunk_eig=m["min_shrunk_eig"],
                inv_max_err=m["inv_max_err"],
                rna_plates=frozenset(m["rna_plates"]),
                det_plates=frozenset(m["det_plates"]),
                ctrl_rna_ids=frozenset(int(x) for x in m["ctrl_rna_ids"]),
                W=W,
                W_inv=W_inv,
                w_sha256=m["w_sha256"],
            )
    return out


class LincsMatrixStore:
    """只读 LINCS Level 3 引用式表达读取器。不在磁盘复制表达矩阵。"""

    def __init__(
        self,
        gctx_path: Path,
        matrix_bytes: int,
        matrix_mtime: int,
        genes_entrez: np.ndarray,
        gctx_columns: np.ndarray,
        pool_medians_npz: Path,
        *,
        backend: str = "gctx",
        override_raw_rows: dict[int, np.ndarray] | None = None,
    ) -> None:
        self.gctx_path = Path(gctx_path)
        self.matrix_bytes = int(matrix_bytes)
        self.matrix_mtime = int(matrix_mtime)
        self.genes_entrez = np.asarray(genes_entrez, dtype=np.int64)
        self.gctx_columns = np.asarray(gctx_columns, dtype=np.int64)
        self.backend = backend
        self.override_raw_rows = override_raw_rows or {}
        self._hf: h5py.File | None = None
        self._shm_expr = None

        st = self.gctx_path.stat()
        if st.st_size != self.matrix_bytes or st.st_mtime_ns != self.matrix_mtime:
            raise ValueError(f"LINCS GCTX stat mismatch: {self.gctx_path}")

        with np.load(pool_medians_npz, allow_pickle=False) as z:
            self.pool_ids = np.array(z["pool_ids"], dtype=np.int64)
            self.pool_medians = np.array(z["medians"], dtype=np.float64)
            if not np.array_equal(z["genes_entrez"].astype(np.int64), self.genes_entrez):
                raise ValueError("LINCS pool_medians gene order mismatch")
        self._pool_to_idx = {int(p): i for i, p in enumerate(self.pool_ids)}

    def _ensure_open(self) -> None:
        if self.backend == "shm":
            if self._shm_expr is None:
                from observations import Expression
                self._shm_expr = Expression()
            return
        if self._hf is None:
            hf = h5py.File(self.gctx_path, "r")
            rid = hf["0/META/ROW/id"][:].astype(np.int64)
            if not np.array_equal(rid[self.gctx_columns], self.genes_entrez):
                hf.close()
                raise ValueError("LINCS GCTX gene axis mismatch")
            self._hf = hf

    def close(self) -> None:
        if self._hf is not None:
            self._hf.close()
            self._hf = None
        if self._shm_expr is not None and getattr(self._shm_expr, "tmp", None) is not None:
            self._shm_expr.tmp.cleanup()
            self._shm_expr = None

    def get_raw_rows(self, matrix_rows: Sequence[int] | np.ndarray) -> np.ndarray:
        rows = np.asarray(matrix_rows, dtype=np.int64)
        if len(rows) == 0:
            return np.empty((0, len(self.genes_entrez)), dtype=np.float64)
        out = np.empty((len(rows), len(self.genes_entrez)), dtype=np.float64)
        miss_pos: list[int] = []
        miss_rows: list[int] = []
        for pos, r in enumerate(rows.tolist()):
            if r in self.override_raw_rows:
                out[pos] = self.override_raw_rows[r]
            else:
                miss_pos.append(pos)
                miss_rows.append(r)
        if miss_rows:
            self._ensure_open()
            mr = np.asarray(miss_rows, dtype=np.int64)
            if self.backend == "shm":
                vals = self._shm_expr(mr).astype(np.float64)
            else:
                mat = self._hf["0/DATA/0/matrix"]
                order = np.argsort(mr)
                sorted_r = mr[order]
                vals_sorted = np.empty((len(sorted_r), len(self.genes_entrez)), dtype=np.float64)
                chunks = np.split(np.arange(len(sorted_r)), np.flatnonzero(np.diff(sorted_r // 262)) + 1)
                for idx_chunk in chunks:
                    rr = sorted_r[idx_chunk]
                    c0 = int(rr[0] // 262) * 262
                    c1 = int(rr[-1]) + 1
                    block = mat[c0:c1, :]
                    vals_sorted[idx_chunk] = block[rr - c0][:, self.gctx_columns]
                vals = np.empty_like(vals_sorted)
                vals[order] = vals_sorted
            out[miss_pos] = vals
        validate_finite_expression(out, "lincs_raw")
        return out

    def get_pool_median(self, pool_id: int) -> np.ndarray:
        return self.pool_medians[self._pool_to_idx[int(pool_id)]]

    def get_delta(self, matrix_rows: Sequence[int] | np.ndarray, pools: Sequence[int] | np.ndarray) -> np.ndarray:
        raw = self.get_raw_rows(matrix_rows)
        if len(raw) == 0:
            return raw
        p_idx = [self._pool_to_idx[int(p)] for p in pools]
        delta = raw - self.pool_medians[p_idx]
        validate_finite_expression(delta, "lincs_delta")
        return delta


class HmsMatrixStore:
    """只读 HMS GEO GSE70138 Level 3 引用式表达读取器，按板内 DMSO 中位数差 -> 签名内板等权 -> 库等权实时汇总。"""

    def __init__(
        self,
        geo_path: Path,
        geo_bytes: int,
        geo_mtime: int,
        genes_entrez: np.ndarray,
        expr_instances_df: pd.DataFrame,
        conditions_df: pd.DataFrame,
        *,
        override_geo_insts: dict[str, np.ndarray] | None = None,
        override_counts: dict[str, float] | None = None,
    ) -> None:
        self.geo_path = Path(geo_path)
        self.geo_bytes = int(geo_bytes)
        self.geo_mtime = int(geo_mtime)
        self.genes_entrez = np.asarray(genes_entrez, dtype=np.int64)
        self.override_geo_insts = override_geo_insts or {}
        self.override_counts = override_counts or {}

        st = self.geo_path.stat()
        if st.st_size != self.geo_bytes or st.st_mtime_ns != self.geo_mtime:
            raise ValueError(f"HMS GEO GCTX stat mismatch: {self.geo_path}")

        self.inst_df = expr_instances_df.copy()
        self.cond_df = conditions_df.copy()
        self._inst_rows: dict[str, int] = dict(
            zip(self.inst_df["inst_id"].astype(str), self.inst_df["geo_col_idx"].astype(int))
        )
        self._plate_dmso_insts: dict[str, list[str]] = (
            self.inst_df[self.inst_df["pert_type"].eq("ctl_vehicle")]
            .sort_values("inst_id")
            .groupby("det_plate")["inst_id"]
            .apply(list)
            .to_dict()
        )
        # bio_cond_group -> list of (library_id, sig_id, [(inst_id, det_plate), ...])
        trt = self.inst_df[self.inst_df["pert_type"].eq("trt_cp")].sort_values(
            ["biological_condition_group", "library_id", "sig_id", "det_plate", "inst_id"]
        )
        self._cond_spec: dict[str, list[list[tuple[str, str]]]] = {}
        for bcg, g_bcg in trt.groupby("biological_condition_group", sort=False):
            libs_list: list[list[tuple[str, str]]] = []
            for _, g_lib in g_bcg.groupby("library_id", sort=True):
                libs_list.append(list(zip(g_lib["inst_id"].astype(str), g_lib["det_plate"].astype(str))))
            self._cond_spec[str(bcg)] = libs_list

        self._count_by_bcg: dict[str, float] = dict(
            zip(self.cond_df["biological_condition_group"].astype(str), self.cond_df["rel_nuc_count_72h"].astype(float))
        )
        self._raw_cache: dict[str, np.ndarray] | None = None

    def _load_all_mcf7_raw(self) -> dict[str, np.ndarray]:
        if self._raw_cache is not None:
            return self._raw_cache
        uniq_insts = sorted(self._inst_rows.keys())
        col_idx = np.array([self._inst_rows[k] for k in uniq_insts], dtype=np.int64)
        with h5py.File(self.geo_path, "r") as f:
            rid = f["0/META/ROW/id"].asstr()[:].astype(np.int64)
            cid = f["0/META/COL/id"].asstr()[:]
            g_cols = pd.Index(rid).get_indexer(self.genes_entrez)
            if (g_cols < 0).any():
                raise ValueError("HMS GEO gene axis missing genes")
            if not np.array_equal(cid[col_idx], np.asarray(uniq_insts, dtype=str)):
                raise ValueError("HMS GEO inst_id index mismatch")
            m = f["0/DATA/0/matrix"]
            order = np.argsort(col_idx)
            x = np.empty((len(col_idx), len(self.genes_entrez)), dtype=np.float64)
            for j in range(0, len(order), 128):
                ii = order[j : j + 128]
                x[ii] = m[col_idx[ii], :][:, g_cols]
        validate_finite_expression(x, "hms_geo_raw")
        self._raw_cache = {k: x[i] for i, k in enumerate(uniq_insts)}
        return self._raw_cache

    def _get_inst_vec(self, inst_id: str) -> np.ndarray:
        if inst_id in self.override_geo_insts:
            v = np.asarray(self.override_geo_insts[inst_id], dtype=np.float64)
            validate_finite_expression(v, f"hms_override[{inst_id}]")
            return v
        return self._load_all_mcf7_raw()[inst_id]

    def get_condition_expr_delta(self, bcg: str) -> np.ndarray:
        libs = self._cond_spec[str(bcg)]
        lib_deltas = []
        for inst_plate_list in libs:
            plate_deltas = []
            for inst_id, det_plate in inst_plate_list:
                x_t = self._get_inst_vec(inst_id)
                dmso_ids = self._plate_dmso_insts[det_plate]
                dmso_mat = np.stack([self._get_inst_vec(d_id) for d_id in dmso_ids], axis=0)
                plate_deltas.append(x_t - np.median(dmso_mat, axis=0))
            lib_deltas.append(np.mean(plate_deltas, axis=0))
        out = np.mean(lib_deltas, axis=0)
        validate_finite_expression(out, f"hms_delta[{bcg}]")
        return out.astype(np.float32)

    def get_condition_count(self, bcg: str) -> float:
        key = str(bcg)
        val = float(self.override_counts[key]) if key in self.override_counts else self._count_by_bcg[key]
        if not np.isfinite(val):
            raise ValueError(f"non-finite HMS count for {bcg}")
        return val


class CtrpValueStore:
    """只读 CTRP post-QC ATP 对照比存储，保留原始未截断值与双孔指针。"""

    def __init__(
        self,
        ctrp_obs_df: pd.DataFrame,
        *,
        override_pv_by_obs: dict[int, float] | None = None,
    ) -> None:
        self.obs_df = ctrp_obs_df
        self.pv = self.obs_df["cpd_avg_pv"].to_numpy(dtype=np.float64, copy=False)
        self.override_pv_by_obs = override_pv_by_obs or {}
        if not np.isfinite(self.pv).all():
            raise ValueError("non-finite CTRP cpd_avg_pv")

    def get_pv(self, obs_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        ids = np.asarray(obs_ids, dtype=np.int64)
        if len(ids) == 0:
            return np.empty((0, 1), dtype=np.float32)
        vals = self.pv[ids].astype(np.float64, copy=True)
        if self.override_pv_by_obs:
            for i, oid in enumerate(ids.tolist()):
                if oid in self.override_pv_by_obs:
                    vals[i] = float(self.override_pv_by_obs[oid])
        if not np.isfinite(vals).all():
            raise ValueError("non-finite CTRP pv")
        return vals.astype(np.float32)[:, None]


def check_prediction_input_whitelist(inputs: dict[str, Any]) -> None:
    """校验预测端输入严格满足白名单，禁止泄漏身份/板孔/质控/目标缺测字段。"""
    extra = set(inputs.keys()) - ALLOWED_PREDICTION_INPUT_KEYS
    if extra:
        raise ValueError(f"forbidden keys in prediction inputs: {sorted(extra)}")
    for k in inputs.keys():
        kl = k.lower()
        for bad in FORBIDDEN_INPUT_SUBSTRINGS:
            if bad in kl:
                raise ValueError(f"forbidden key substring '{bad}' in prediction input '{k}'")


class Stage3Dataset:
    """第三阶段首版数据集（stage3_v1）统一只读接口。

    支持任务：
    - A: HMS MCF7 给药前新药预测（上下文长度 0，固定查询 6 档，双终点独立掩码）
    - C: HMS MCF7 早测 24 h 实测表达 -> 72 h 核计数比（单档）
    - B_lincs: LINCS 跨板跨剂量掩码预测（支持 observed/empty 上下文，delta/white 两种表示）
    - D_lincs: LINCS 跨板同条件重复预测（支持 observed/empty 上下文，delta/white 两种表示）
    - B_ctrp: CTRP 同实验连续剂量片段掩码预测（支持 observed/empty 上下文，原始未截断 ATP 比）
    """

    def __init__(
        self,
        release_path: Path | str,
        *,
        verify_hashes: bool = True,
        lincs_backend: str = "gctx",
        override_lincs_raw: dict[int, np.ndarray] | None = None,
        override_hms_geo_insts: dict[str, np.ndarray] | None = None,
        override_hms_counts: dict[str, float] | None = None,
        override_ctrp_pv: dict[int, float] | None = None,
    ) -> None:
        p = Path(release_path).resolve()
        if (p / "artifact_pointer.json").exists():
            ptr = json.loads((p / "artifact_pointer.json").read_text())
            self.run_dir: Path | None = p
            self.root = Path(ptr["artifact_dir"]).resolve()
        else:
            self.run_dir = None
            self.root = p

        manifest_path = self.root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"missing manifest.json under {self.root}")
        self.manifest = json.loads(manifest_path.read_text())
        self.manifest_sha256 = sha256_file(manifest_path)

        if verify_hashes:
            for rel, expected in self.manifest["files"].items():
                fp = self.root / rel
                if not fp.exists():
                    raise FileNotFoundError(f"missing release file: {fp}")
                got = sha256_file(fp)
                if got != expected:
                    raise ValueError(f"checksum mismatch for {rel}: expected {expected}, got {got}")

        # 核对上游实体轴并只加载 chem.npy 前 3,072 维原始指纹
        up = self.manifest["upstream"]
        plat_root = Path(up["platform_root"])
        if sha256_file(plat_root / "manifest.json") != up["platform_manifest_sha256"]:
            raise ValueError("platform bulk_20261218_v1 manifest checksum mismatch")
        self.genes_entrez = np.load(plat_root / "entities/genes.npy", allow_pickle=False).astype(np.int64)
        self.genes_entrez.flags.writeable = False
        if sha256_array(self.genes_entrez) != self.manifest["genes_sha256"]:
            raise ValueError("genes_entrez checksum mismatch")

        drugs_df = pd.read_parquet(plat_root / "entities/drugs.parquet").sort_values("drug_idx").reset_index(drop=True)
        drugs_npy = np.load(plat_root / "entities/drugs.npy", allow_pickle=False).astype(str)
        if not np.array_equal(drugs_df["inchikey"].to_numpy(dtype=str), drugs_npy):
            raise ValueError("platform drugs.parquet vs drugs.npy inchikey mismatch")
        self._drug_inchikey = drugs_npy
        self._drug_group = drugs_df["group_id"].to_numpy(dtype=str)

        chem_mmap = np.load(plat_root / "entities/chem.npy", mmap_mode="r", allow_pickle=False)
        if chem_mmap.shape != (len(drugs_df), 3284):
            raise ValueError(f"unexpected chem.npy shape: {chem_mmap.shape}")
        self._chem_fp_3072 = np.array(chem_mmap[:, :3072], dtype=np.float32)
        if not np.isfinite(self._chem_fp_3072).all():
            raise ValueError("non-finite values in chem.npy[:, :3072]")
        self._chem_fp_3072.flags.writeable = False

        # 加载索引表（只读）
        self.lincs_obs = pd.read_parquet(self.root / "observations/lincs_obs.parquet")
        self.lincs_ctrl = pd.read_parquet(self.root / "observations/lincs_controls.parquet")
        self.ctrp_obs = pd.read_parquet(self.root / "observations/ctrp_obs.parquet")
        self.hms_cond = pd.read_parquet(self.root / "observations/hms_mcf7_conditions.parquet")
        self.hms_inst = pd.read_parquet(self.root / "observations/hms_mcf7_expr_instances.parquet")

        self.splits_pre = pd.read_parquet(self.root / "splits/pretrain_groups.parquet")
        self.splits_hms_cv = pd.read_parquet(self.root / "splits/hms_mcf7_cv.parquet")
        self.splits_hms_swap = pd.read_parquet(self.root / "splits/hms_mcf7_libswap.parquet")

        self.tasks_hms_a = pd.read_parquet(self.root / "tasks/hms_a_structures.parquet")
        self.tasks_hms_c = pd.read_parquet(self.root / "tasks/hms_c_conditions.parquet")
        self.tasks_lincs_d = pd.read_parquet(self.root / "tasks/lincs_d_pairs.parquet")
        self.tasks_lincs_b_pairs = pd.read_parquet(self.root / "tasks/lincs_b_pairs.parquet")
        self.tasks_lincs_b_masks = pd.read_parquet(self.root / "tasks/lincs_b_masks.parquet")
        self.tasks_ctrp_b_series = pd.read_parquet(self.root / "tasks/ctrp_b_series.parquet")
        self.tasks_ctrp_b_masks = pd.read_parquet(self.root / "tasks/ctrp_b_masks.parquet")

        # 快速查表结构
        self._lincs_obs_mrows = self.lincs_obs["matrix_row"].to_numpy(dtype=np.int64)
        self._lincs_obs_pools = self.lincs_obs["pool"].to_numpy(dtype=np.int64)
        self._lincs_obs_doses = self.lincs_obs["pert_dose"].to_numpy(dtype=np.float32)
        self._lincs_obs_log10 = self.lincs_obs["log10_dose"].to_numpy(dtype=np.float32)
        self._lincs_pool_ctrl_rnas: dict[int, frozenset[int]] = (
            self.lincs_ctrl.groupby("pool")["rna_id"].agg(frozenset).to_dict()
        )
        self._lincs_b_pair_by_id = self.tasks_lincs_b_pairs.set_index("pair_id")

        self._ctrp_series_start = self.tasks_ctrp_b_series["obs_start"].to_numpy(dtype=np.int64)
        self._ctrp_series_len = self.tasks_ctrp_b_series["n_doses"].to_numpy(dtype=np.int64)
        self._ctrp_obs_doses = self.ctrp_obs["dose_uM"].to_numpy(dtype=np.float32)
        self._ctrp_obs_log10 = self.ctrp_obs["log10_dose"].to_numpy(dtype=np.float32)
        self._ctrp_obs_post_rows = self.ctrp_obs["post_row"].to_numpy(dtype=np.int64)
        self._ctrp_obs_first_well = self.ctrp_obs["first_well_row"].to_numpy(dtype=np.int64)
        self._ctrp_obs_last_well = self.ctrp_obs["last_well_row"].to_numpy(dtype=np.int64)

        self._hms_cond_by_bcg = self.hms_cond.set_index("biological_condition_group")

        # 白化变换
        self.whiteners = load_whiteners(
            self.root / "transforms/lincs_whitening.npz",
            self.root / "transforms/lincs_whitening_meta.json",
        )

        # 引用式原始数值存储（懒加载原始矩阵）
        gctx_cols = np.asarray(self.manifest["lincs_gctx_columns"], dtype=np.int64)
        self.lincs_store = LincsMatrixStore(
            Path(up["lincs_gctx_path"]),
            int(up["lincs_gctx_bytes"]),
            int(up["lincs_gctx_mtime"]),
            self.genes_entrez,
            gctx_cols,
            self.root / "transforms/lincs_pool_medians.npz",
            backend=lincs_backend,
            override_raw_rows=override_lincs_raw,
        )
        self.hms_store = HmsMatrixStore(
            Path(up["hms_geo_gctx_path"]),
            int(up["hms_geo_gctx_bytes"]),
            int(up["hms_geo_gctx_mtime"]),
            self.genes_entrez,
            self.hms_inst,
            self.hms_cond,
            override_geo_insts=override_hms_geo_insts,
            override_counts=override_hms_counts,
        )
        self.ctrp_store = CtrpValueStore(self.ctrp_obs, override_pv_by_obs=override_ctrp_pv)

    def close(self) -> None:
        self.lincs_store.close()

    def __enter__(self) -> "Stage3Dataset":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _chem_fp(self, drug_idx: int, expected_inchikey: str) -> np.ndarray:
        di = int(drug_idx)
        if self._drug_inchikey[di] != expected_inchikey:
            raise ValueError(
                f"drug_idx {di} inchikey mismatch: platform={self._drug_inchikey[di]} vs record={expected_inchikey}"
            )
        return self._chem_fp_3072[di].copy()

    # ---------- 划分索引查询 ----------

    def hms_indices(
        self,
        task: str,
        *,
        protocol: str = "hms_mcf7_cv",
        fold: int = 0,
        budget: str = "ball",
        split: str = "train",
    ) -> np.ndarray:
        """返回指定协议、折、预算与划分下 HMS A 或 C 任务表中的合法行号。"""
        if task not in ("A", "C"):
            raise ValueError(f"hms_indices expects task 'A' or 'C', got {task}")
        df = self.tasks_hms_a if task == "A" else self.tasks_hms_c
        if protocol == "hms_mcf7_pos_ctrl_qc":
            if split != "qc_only":
                raise ValueError("pos_ctrl_qc only supports split='qc_only'")
            return np.flatnonzero(df["positive_control"].to_numpy(dtype=bool)).astype(np.int64)
        if protocol == "hms_mcf7_cv":
            sub = self.splits_hms_cv[
                self.splits_hms_cv["fold"].eq(int(fold))
                & self.splits_hms_cv["budget"].eq(str(budget))
                & self.splits_hms_cv["split"].eq(str(split))
            ]
            allowed_groups = set(sub["group_id"])
            mask = (~df["positive_control"].to_numpy(dtype=bool)) & df["group_id"].isin(allowed_groups).to_numpy()
            return np.flatnonzero(mask).astype(np.int64)
        if protocol in ("hms_mcf7_libswap_005_to_006", "hms_mcf7_libswap_006_to_005"):
            sub = self.splits_hms_swap[
                self.splits_hms_swap["protocol"].eq(protocol) & self.splits_hms_swap["split"].eq(str(split))
            ]
            allowed_groups = set(sub["group_id"])
            mask = (~df["positive_control"].to_numpy(dtype=bool)) & df["group_id"].isin(allowed_groups).to_numpy()
            return np.flatnonzero(mask).astype(np.int64)
        raise ValueError(f"unknown HMS protocol: {protocol}")

    def pretrain_indices(
        self,
        task: str,
        *,
        split: str = "train",
        eval_pairs_only: bool | None = None,
    ) -> np.ndarray:
        """返回预训练任务（B_lincs / D_lincs / B_ctrp）在 train 或 val 下的行号。"""
        if split not in ("train", "val"):
            raise ValueError(f"pretrain split must be 'train' or 'val', got {split}")
        if eval_pairs_only is None:
            eval_pairs_only = split == "val"
        if task == "D_lincs":
            df = self.tasks_lincs_d
            m = df["split"].eq(split)
            if eval_pairs_only:
                m = m & df["is_eval_pair"]
            return np.flatnonzero(m.to_numpy()).astype(np.int64)
        if task == "B_lincs":
            df = self.tasks_lincs_b_masks
            m = df["split"].eq(split)
            if eval_pairs_only:
                m = m & df["is_eval_pair"]
            return np.flatnonzero(m.to_numpy()).astype(np.int64)
        if task == "B_ctrp":
            df = self.tasks_ctrp_b_masks
            m = df["split"].eq(split)
            return np.flatnonzero(m.to_numpy()).astype(np.int64)
        raise ValueError(f"unknown pretrain task: {task}")

    # ---------- 预测输入（严格禁止触发目标加载） ----------

    def get_prediction_inputs(
        self,
        task: str,
        index: int,
        *,
        direction: int = 0,
        representation: str | None = None,
        context_mode: str | None = None,
    ) -> dict[str, Any]:
        """仅返回预测端允许可见的输入。不加载也不依赖任何隐藏目标。"""
        idx = int(index)
        if task == "A":
            if context_mode not in (None, "empty"):
                raise ValueError(f"Task A forbids post-dose context, got context_mode={context_mode}")
            if representation not in (None, "delta"):
                raise ValueError(f"Task A uses unwhitened delta expression, got representation={representation}")
            row = self.tasks_hms_a.iloc[idx]
            doses = HMS_FIXED_DOSES_UM.copy()
            out = {
                "task": "A",
                "source": "HMS",
                "cell_id": str(row["ModelID"]),
                "chem_fp": self._chem_fp(int(row["drug_idx"]), str(row["inchikey"])),
                "query_doses_uM": doses,
                "query_log10_doses": np.log10(doses).astype(np.float32),
                "query_time_h": np.array([24.0, 72.0], dtype=np.float32),
                "query_endpoints": ("expr24_delta", "rel_nuc_count_72h"),
                "context_doses_uM": np.empty((0,), dtype=np.float32),
                "context_log10_doses": np.empty((0,), dtype=np.float32),
                "context_time_h": np.empty((0,), dtype=np.float32),
                "context_endpoints": (),
                "context_obs": np.empty((0, len(self.genes_entrez)), dtype=np.float32),
                "context_valid_mask": np.empty((0,), dtype=bool),
                "context_mode": "empty",
                "representation": "delta",
            }
            check_prediction_input_whitelist(out)
            return out

        if task == "C":
            if context_mode not in (None, "observed"):
                raise ValueError(f"Task C requires observed 24h expression context, got context_mode={context_mode}")
            if representation not in (None, "delta"):
                raise ValueError(f"Task C uses unwhitened delta expression, got representation={representation}")
            row = self.tasks_hms_c.iloc[idx]
            dose = np.array([float(row["dose_uM"])], dtype=np.float32)
            log10_d = np.array([float(row["log10_dose"])], dtype=np.float32)
            has_expr = bool(row["has_expr24"])
            if has_expr:
                expr_vec = self.hms_store.get_condition_expr_delta(str(row["biological_condition_group"]))[None, :]
            else:
                expr_vec = np.full((1, len(self.genes_entrez)), np.nan, dtype=np.float32)
            out = {
                "task": "C",
                "source": "HMS",
                "cell_id": str(row["ModelID"]),
                "chem_fp": self._chem_fp(int(row["drug_idx"]), str(row["inchikey"])),
                "query_doses_uM": dose,
                "query_log10_doses": log10_d,
                "query_time_h": np.array([72.0], dtype=np.float32),
                "query_endpoints": ("rel_nuc_count_72h",),
                "context_doses_uM": dose.copy(),
                "context_log10_doses": log10_d.copy(),
                "context_time_h": np.array([24.0], dtype=np.float32),
                "context_endpoints": ("expr24_delta",),
                "context_obs": expr_vec,
                "context_valid_mask": np.array([has_expr], dtype=bool),
                "context_mode": "observed",
                "representation": "delta",
            }
            check_prediction_input_whitelist(out)
            return out

        cmode = "observed" if context_mode is None else context_mode
        if cmode not in ("observed", "empty"):
            raise ValueError(f"invalid context_mode: {cmode}")

        if task == "D_lincs":
            rep = "delta" if representation is None else representation
            if direction not in (0, 1):
                raise ValueError("direction must be 0 or 1")
            if rep not in ("delta", "white"):
                raise ValueError("representation must be 'delta' or 'white'")
            row = self.tasks_lincs_d.iloc[idx]
            dose = np.array([float(row["pert_dose"])], dtype=np.float32)
            log10_d = np.array([float(row["log10_dose"])], dtype=np.float32)
            if cmode == "empty":
                ctx_d = np.empty((0,), dtype=np.float32)
                ctx_ld = np.empty((0,), dtype=np.float32)
                ctx_t = np.empty((0,), dtype=np.float32)
                ctx_obs = np.empty((0, len(self.genes_entrez)), dtype=np.float32)
                ctx_valid = np.empty((0,), dtype=bool)
            else:
                src_obs_id = int(row["obs_id_a"] if direction == 0 else row["obs_id_b"])
                mrow = self._lincs_obs_mrows[src_obs_id]
                pool = self._lincs_obs_pools[src_obs_id]
                delta = self.lincs_store.get_delta([mrow], [pool])
                if rep == "white":
                    ctx_obs = self._whiten_pair_delta(
                        delta,
                        transform_id=str(row["transform_id"]),
                        rna_plate_a=str(row["rna_plate_a"]),
                        rna_plate_b=str(row["rna_plate_b"]),
                        det_plate_a=str(row["det_plate_a"]),
                        det_plate_b=str(row["det_plate_b"]),
                        pool_a=int(row["pool_a"]),
                        pool_b=int(row["pool_b"]),
                    )
                else:
                    ctx_obs = delta.astype(np.float32)
                ctx_d = dose.copy()
                ctx_ld = log10_d.copy()
                ctx_t = np.array([24.0], dtype=np.float32)
                ctx_valid = np.array([True], dtype=bool)
            out = {
                "task": "D_lincs",
                "source": "LINCS_2020_L3",
                "cell_id": str(row["ModelID"]),
                "chem_fp": self._chem_fp(int(row["drug_idx"]), str(row["inchikey"])),
                "query_doses_uM": dose,
                "query_log10_doses": log10_d,
                "query_time_h": np.array([24.0], dtype=np.float32),
                "query_endpoints": (f"expr24_{rep}",),
                "context_doses_uM": ctx_d,
                "context_log10_doses": ctx_ld,
                "context_time_h": ctx_t,
                "context_endpoints": (f"expr24_{rep}",) if cmode == "observed" else (),
                "context_obs": ctx_obs,
                "context_valid_mask": ctx_valid,
                "context_mode": cmode,
                "representation": rep,
            }
            check_prediction_input_whitelist(out)
            return out

        if task == "B_lincs":
            rep = "delta" if representation is None else representation
            if direction not in (0, 1):
                raise ValueError("direction must be 0 or 1")
            if rep not in ("delta", "white"):
                raise ValueError("representation must be 'delta' or 'white'")
            mrow_t = self.tasks_lincs_b_masks.iloc[idx]
            pair = self._lincs_b_pair_by_id.loc[int(mrow_t["pair_id"])]
            obs_a = np.asarray(pair["obs_ids_a"], dtype=np.int64)
            obs_b = np.asarray(pair["obs_ids_b"], dtype=np.int64)
            src_obs = obs_a if direction == 0 else obs_b
            n_doses = len(src_obs)
            m_start = int(mrow_t["mask_start"])
            m_width = int(mrow_t["mask_width"])
            tgt_slots = np.arange(m_start, m_start + m_width, dtype=np.int64)
            ctx_slots = np.array([i for i in range(n_doses) if not (m_start <= i < m_start + m_width)], dtype=np.int64)

            q_doses = self._lincs_obs_doses[src_obs[tgt_slots]].copy()
            q_log10 = self._lincs_obs_log10[src_obs[tgt_slots]].copy()

            if cmode == "empty":
                ctx_d = np.empty((0,), dtype=np.float32)
                ctx_ld = np.empty((0,), dtype=np.float32)
                ctx_t = np.empty((0,), dtype=np.float32)
                ctx_obs = np.empty((0, len(self.genes_entrez)), dtype=np.float32)
                ctx_valid = np.empty((0,), dtype=bool)
            else:
                ctx_ids = src_obs[ctx_slots]
                delta = self.lincs_store.get_delta(self._lincs_obs_mrows[ctx_ids], self._lincs_obs_pools[ctx_ids])
                if rep == "white":
                    ctx_obs = self._whiten_pair_delta(
                        delta,
                        transform_id=str(pair["transform_id"]),
                        rna_plate_a=str(pair["rna_plate_a"]),
                        rna_plate_b=str(pair["rna_plate_b"]),
                        det_plate_a=str(pair["det_plate_a"]),
                        det_plate_b=str(pair["det_plate_b"]),
                        pool_a=int(pair["pool_a"]),
                        pool_b=int(pair["pool_b"]),
                    )
                else:
                    ctx_obs = delta.astype(np.float32)
                ctx_d = self._lincs_obs_doses[ctx_ids].copy()
                ctx_ld = self._lincs_obs_log10[ctx_ids].copy()
                ctx_t = np.full((len(ctx_ids),), 24.0, dtype=np.float32)
                ctx_valid = np.ones((len(ctx_ids),), dtype=bool)

            out = {
                "task": "B_lincs",
                "source": "LINCS_2020_L3",
                "cell_id": str(pair["ModelID"]),
                "chem_fp": self._chem_fp(int(pair["drug_idx"]), str(pair["inchikey"])),
                "query_doses_uM": q_doses,
                "query_log10_doses": q_log10,
                "query_time_h": np.full((len(tgt_slots),), 24.0, dtype=np.float32),
                "query_endpoints": (f"expr24_{rep}",),
                "context_doses_uM": ctx_d,
                "context_log10_doses": ctx_ld,
                "context_time_h": ctx_t,
                "context_endpoints": (f"expr24_{rep}",) if cmode == "observed" else (),
                "context_obs": ctx_obs,
                "context_valid_mask": ctx_valid,
                "context_mode": cmode,
                "representation": rep,
            }
            check_prediction_input_whitelist(out)
            return out

        if task == "B_ctrp":
            if representation not in (None, "native"):
                raise ValueError(f"CTRP only supports native functional scalar, got representation={representation}")
            mrow_t = self.tasks_ctrp_b_masks.iloc[idx]
            sid = int(mrow_t["series_id"])
            srow = self.tasks_ctrp_b_series.iloc[sid]
            obs_start = int(self._ctrp_series_start[sid])
            n_doses = int(self._ctrp_series_len[sid])
            m_start = int(mrow_t["mask_start"])
            m_width = int(mrow_t["mask_width"])
            all_ids = np.arange(obs_start, obs_start + n_doses, dtype=np.int64)
            tgt_ids = all_ids[m_start : m_start + m_width]
            ctx_ids = np.concatenate([all_ids[:m_start], all_ids[m_start + m_width :]])

            q_doses = self._ctrp_obs_doses[tgt_ids].copy()
            q_log10 = self._ctrp_obs_log10[tgt_ids].copy()
            if cmode == "empty":
                ctx_d = np.empty((0,), dtype=np.float32)
                ctx_ld = np.empty((0,), dtype=np.float32)
                ctx_t = np.empty((0,), dtype=np.float32)
                ctx_obs = np.empty((0, 1), dtype=np.float32)
                ctx_valid = np.empty((0,), dtype=bool)
            else:
                ctx_d = self._ctrp_obs_doses[ctx_ids].copy()
                ctx_ld = self._ctrp_obs_log10[ctx_ids].copy()
                ctx_t = np.full((len(ctx_ids),), 72.0, dtype=np.float32)
                ctx_obs = self.ctrp_store.get_pv(ctx_ids)
                ctx_valid = np.ones((len(ctx_ids),), dtype=bool)

            out = {
                "task": "B_ctrp",
                "source": "CTRPv2",
                "cell_id": str(srow["ModelID"]),
                "chem_fp": self._chem_fp(int(srow["drug_idx"]), str(srow["inchikey"])),
                "query_doses_uM": q_doses,
                "query_log10_doses": q_log10,
                "query_time_h": np.full((len(tgt_ids),), 72.0, dtype=np.float32),
                "query_endpoints": ("relative_ATP_pv",),
                "context_doses_uM": ctx_d,
                "context_log10_doses": ctx_ld,
                "context_time_h": ctx_t,
                "context_endpoints": ("relative_ATP_pv",) if cmode == "observed" else (),
                "context_obs": ctx_obs,
                "context_valid_mask": ctx_valid,
                "context_mode": cmode,
                "representation": "native",
            }
            check_prediction_input_whitelist(out)
            return out

        raise ValueError(f"unknown task: {task}")

    def _whiten_pair_delta(
        self,
        delta: np.ndarray,
        *,
        transform_id: str,
        rna_plate_a: str,
        rna_plate_b: str,
        det_plate_a: str,
        det_plate_b: str,
        pool_a: int,
        pool_b: int,
    ) -> np.ndarray:
        wt = self.whiteners[transform_id]
        forb_rnas = self._lincs_pool_ctrl_rnas[pool_a] | self._lincs_pool_ctrl_rnas[pool_b]
        return wt.apply(
            delta,
            self.genes_entrez,
            forbidden_rna_plates=(rna_plate_a, rna_plate_b),
            forbidden_det_plates=(det_plate_a, det_plate_b),
            forbidden_ctrl_rna_ids=forb_rnas,
            out_dtype=np.float32,
        )

    # ---------- 目标真值与独立有效掩码 ----------

    def get_targets(
        self,
        task: str,
        index: int,
        *,
        direction: int = 0,
        representation: str | None = None,
        context_mode: str | None = None,
    ) -> dict[str, Any]:
        """返回目标真值以及相互独立的 measured / visible / score 掩码。"""
        idx = int(index)
        if task == "A":
            if context_mode not in (None, "empty"):
                raise ValueError(f"Task A forbids post-dose context, got context_mode={context_mode}")
            if representation not in (None, "delta"):
                raise ValueError(f"Task A uses unwhitened delta expression, got representation={representation}")
            row = self.tasks_hms_a.iloc[idx]
            bcgs = list(row["bcg_by_dose"])
            expr = np.full((6, len(self.genes_entrez)), np.nan, dtype=np.float32)
            count = np.full((6, 1), np.nan, dtype=np.float32)
            expr_valid = np.zeros((6,), dtype=bool)
            count_valid = np.zeros((6,), dtype=bool)
            for j, bcg in enumerate(bcgs):
                if bcg is None or (isinstance(bcg, float) and np.isnan(bcg)) or bcg == "":
                    continue
                crow = self._hms_cond_by_bcg.loc[str(bcg)]
                if bool(crow["has_expr24"]):
                    expr[j] = self.hms_store.get_condition_expr_delta(str(bcg))
                    expr_valid[j] = True
                if bool(crow["has_count72"]):
                    count[j, 0] = self.hms_store.get_condition_count(str(bcg))
                    count_valid[j] = True
            return {
                "target_expr": expr,
                "target_count": count,
                "expr_measured_mask": expr_valid.copy(),
                "expr_valid_mask": expr_valid.copy(),
                "expr_score_mask": expr_valid.copy(),
                "count_measured_mask": count_valid.copy(),
                "count_valid_mask": count_valid.copy(),
                "count_score_mask": count_valid.copy(),
                "visible_mask": np.zeros((6,), dtype=bool),
                "units": {
                    "expr24": "level3_delta_vs_plate_dmso_median",
                    "count72": "relative_nuclear_count_ratio",
                },
            }

        if task == "C":
            if context_mode not in (None, "observed"):
                raise ValueError(f"Task C requires observed context, got context_mode={context_mode}")
            if representation not in (None, "delta"):
                raise ValueError(f"Task C uses unwhitened delta expression, got representation={representation}")
            row = self.tasks_hms_c.iloc[idx]
            bcg = str(row["biological_condition_group"])
            has_expr = bool(row["has_expr24"])
            has_count = bool(row["has_count72"])
            val = self.hms_store.get_condition_count(bcg) if has_count else np.nan
            paired_ok = has_expr and has_count
            return {
                "target_obs": np.array([[val]], dtype=np.float32),
                "target_measured_mask": np.array([has_count], dtype=bool),
                "target_valid_mask": np.array([has_count], dtype=bool),
                "target_score_mask": np.array([paired_ok], dtype=bool),
                "visible_mask": np.array([has_expr], dtype=bool),
                "units": {"count72": "relative_nuclear_count_ratio"},
            }

        cmode = "observed" if context_mode is None else context_mode
        if cmode not in ("observed", "empty"):
            raise ValueError(f"invalid context_mode: {cmode}")

        if task == "D_lincs":
            rep = "delta" if representation is None else representation
            if direction not in (0, 1):
                raise ValueError("direction must be 0 or 1")
            if rep not in ("delta", "white"):
                raise ValueError("representation must be 'delta' or 'white'")
            row = self.tasks_lincs_d.iloc[idx]
            tgt_obs_id = int(row["obs_id_b"] if direction == 0 else row["obs_id_a"])
            delta = self.lincs_store.get_delta(
                [self._lincs_obs_mrows[tgt_obs_id]],
                [self._lincs_obs_pools[tgt_obs_id]],
            )
            if rep == "white":
                tgt_obs = self._whiten_pair_delta(
                    delta,
                    transform_id=str(row["transform_id"]),
                    rna_plate_a=str(row["rna_plate_a"]),
                    rna_plate_b=str(row["rna_plate_b"]),
                    det_plate_a=str(row["det_plate_a"]),
                    det_plate_b=str(row["det_plate_b"]),
                    pool_a=int(row["pool_a"]),
                    pool_b=int(row["pool_b"]),
                )
            else:
                tgt_obs = delta.astype(np.float32)
            return {
                "target_obs": tgt_obs,
                "target_measured_mask": np.array([True], dtype=bool),
                "target_valid_mask": np.array([True], dtype=bool),
                "target_score_mask": np.array([True], dtype=bool),
                "series_measured_mask": np.array([True, True], dtype=bool),
                "series_visible_mask": np.array([cmode == "observed", False], dtype=bool),
                "series_score_mask": np.array([False, True], dtype=bool),
                "units": {"expr24": f"lincs_level3_{rep}"},
            }

        if task == "B_lincs":
            rep = "delta" if representation is None else representation
            if direction not in (0, 1):
                raise ValueError("direction must be 0 or 1")
            if rep not in ("delta", "white"):
                raise ValueError("representation must be 'delta' or 'white'")
            mrow_t = self.tasks_lincs_b_masks.iloc[idx]
            pair = self._lincs_b_pair_by_id.loc[int(mrow_t["pair_id"])]
            obs_a = np.asarray(pair["obs_ids_a"], dtype=np.int64)
            obs_b = np.asarray(pair["obs_ids_b"], dtype=np.int64)
            tgt_obs_ids = obs_b if direction == 0 else obs_a
            n_doses = len(tgt_obs_ids)
            m_start = int(mrow_t["mask_start"])
            m_width = int(mrow_t["mask_width"])
            tgt_slots = np.arange(m_start, m_start + m_width, dtype=np.int64)
            sel_ids = tgt_obs_ids[tgt_slots]
            delta = self.lincs_store.get_delta(self._lincs_obs_mrows[sel_ids], self._lincs_obs_pools[sel_ids])
            if rep == "white":
                tgt_obs = self._whiten_pair_delta(
                    delta,
                    transform_id=str(pair["transform_id"]),
                    rna_plate_a=str(pair["rna_plate_a"]),
                    rna_plate_b=str(pair["rna_plate_b"]),
                    det_plate_a=str(pair["det_plate_a"]),
                    det_plate_b=str(pair["det_plate_b"]),
                    pool_a=int(pair["pool_a"]),
                    pool_b=int(pair["pool_b"]),
                )
            else:
                tgt_obs = delta.astype(np.float32)

            score_s = np.zeros((n_doses,), dtype=bool)
            score_s[tgt_slots] = True
            vis_s = (~score_s) if cmode == "observed" else np.zeros((n_doses,), dtype=bool)
            return {
                "target_obs": tgt_obs,
                "target_measured_mask": np.ones((len(tgt_slots),), dtype=bool),
                "target_valid_mask": np.ones((len(tgt_slots),), dtype=bool),
                "target_score_mask": np.ones((len(tgt_slots),), dtype=bool),
                "series_measured_mask": np.ones((n_doses,), dtype=bool),
                "series_visible_mask": vis_s,
                "series_score_mask": score_s,
                "units": {"expr24": f"lincs_level3_{rep}"},
            }

        if task == "B_ctrp":
            if representation not in (None, "native"):
                raise ValueError(f"CTRP only supports native functional scalar, got representation={representation}")
            mrow_t = self.tasks_ctrp_b_masks.iloc[idx]
            sid = int(mrow_t["series_id"])
            obs_start = int(self._ctrp_series_start[sid])
            n_doses = int(self._ctrp_series_len[sid])
            m_start = int(mrow_t["mask_start"])
            m_width = int(mrow_t["mask_width"])
            tgt_ids = np.arange(obs_start + m_start, obs_start + m_start + m_width, dtype=np.int64)
            tgt_obs = self.ctrp_store.get_pv(tgt_ids)
            score_s = np.zeros((n_doses,), dtype=bool)
            score_s[m_start : m_start + m_width] = True
            vis_s = (~score_s) if cmode == "observed" else np.zeros((n_doses,), dtype=bool)
            return {
                "target_obs": tgt_obs,
                "target_measured_mask": np.ones((m_width,), dtype=bool),
                "target_valid_mask": np.ones((m_width,), dtype=bool),
                "target_score_mask": np.ones((m_width,), dtype=bool),
                "series_measured_mask": np.ones((n_doses,), dtype=bool),
                "series_visible_mask": vis_s,
                "series_score_mask": score_s,
                "units": {"atp72": "relative_ATP_pv_unclipped"},
            }

        raise ValueError(f"unknown task: {task}")

    # ---------- 审计与追溯信息（不进入预测输入） ----------

    def get_audit(
        self,
        task: str,
        index: int,
        *,
        direction: int = 0,
        representation: str | None = None,
        context_mode: str | None = None,
    ) -> dict[str, Any]:
        idx = int(index)
        if task == "A":
            row = self.tasks_hms_a.iloc[idx].to_dict()
            row["bcg_by_dose"] = list(row["bcg_by_dose"])
            row["version"] = self.manifest["version"]
            return row
        if task == "C":
            row = self.tasks_hms_c.iloc[idx].to_dict()
            row["version"] = self.manifest["version"]
            return row
        cmode = "observed" if context_mode is None else context_mode
        if task == "D_lincs":
            rep = "delta" if representation is None else representation
            row = self.tasks_lincs_d.iloc[idx].to_dict()
            src_id = int(row["obs_id_a"] if direction == 0 else row["obs_id_b"])
            tgt_id = int(row["obs_id_b"] if direction == 0 else row["obs_id_a"])
            row.update({
                "direction": int(direction),
                "representation": rep,
                "context_mode": cmode,
                "src_obs_id": src_id,
                "tgt_obs_id": tgt_id,
                "src_matrix_row": int(self._lincs_obs_mrows[src_id]),
                "tgt_matrix_row": int(self._lincs_obs_mrows[tgt_id]),
                "src_pool": int(self._lincs_obs_pools[src_id]),
                "tgt_pool": int(self._lincs_obs_pools[tgt_id]),
                "version": self.manifest["version"],
            })
            return row
        if task == "B_lincs":
            rep = "delta" if representation is None else representation
            mrow_t = self.tasks_lincs_b_masks.iloc[idx]
            pair = self._lincs_b_pair_by_id.loc[int(mrow_t["pair_id"])].to_dict()
            obs_a = np.asarray(pair["obs_ids_a"], dtype=np.int64)
            obs_b = np.asarray(pair["obs_ids_b"], dtype=np.int64)
            src_obs = obs_a if direction == 0 else obs_b
            tgt_obs = obs_b if direction == 0 else obs_a
            m_start = int(mrow_t["mask_start"])
            m_width = int(mrow_t["mask_width"])
            tgt_slots = list(range(m_start, m_start + m_width))
            ctx_slots = [i for i in range(len(src_obs)) if i not in tgt_slots]
            return {
                "mask_id": int(mrow_t["mask_id"]),
                "pair_id": int(mrow_t["pair_id"]),
                "curve_id": int(pair["curve_id"]),
                "group_id": str(pair["group_id"]),
                "inchikey": str(pair["inchikey"]),
                "drug_idx": int(pair["drug_idx"]),
                "ModelID": str(pair["ModelID"]),
                "project_code": str(pair["project_code"]),
                "split": str(mrow_t["split"]),
                "is_eval_pair": bool(mrow_t["is_eval_pair"]),
                "direction": int(direction),
                "representation": rep,
                "context_mode": cmode,
                "mask_start": m_start,
                "mask_width": m_width,
                "mask_position": MASK_POS_NAMES[int(mrow_t["mask_pos_code"])],
                "pool_a": int(pair["pool_a"]),
                "pool_b": int(pair["pool_b"]),
                "rna_plate_a": str(pair["rna_plate_a"]),
                "rna_plate_b": str(pair["rna_plate_b"]),
                "det_plate_a": str(pair["det_plate_a"]),
                "det_plate_b": str(pair["det_plate_b"]),
                "all_rna_wells_disjoint": bool(pair["all_rna_wells_disjoint"]),
                "transform_id": str(pair["transform_id"]),
                "ctx_obs_ids": src_obs[ctx_slots].tolist(),
                "tgt_obs_ids": tgt_obs[tgt_slots].tolist(),
                "ctx_matrix_rows": self._lincs_obs_mrows[src_obs[ctx_slots]].tolist(),
                "tgt_matrix_rows": self._lincs_obs_mrows[tgt_obs[tgt_slots]].tolist(),
                "version": self.manifest["version"],
            }
        if task == "B_ctrp":
            mrow_t = self.tasks_ctrp_b_masks.iloc[idx]
            sid = int(mrow_t["series_id"])
            srow = self.tasks_ctrp_b_series.iloc[sid]
            obs_start = int(self._ctrp_series_start[sid])
            n_doses = int(self._ctrp_series_len[sid])
            m_start = int(mrow_t["mask_start"])
            m_width = int(mrow_t["mask_width"])
            all_ids = np.arange(obs_start, obs_start + n_doses, dtype=np.int64)
            tgt_ids = all_ids[m_start : m_start + m_width]
            ctx_ids = np.concatenate([all_ids[:m_start], all_ids[m_start + m_width :]])
            return {
                "mask_id": int(mrow_t["mask_id"]),
                "series_id": sid,
                "experiment_id": int(srow["experiment_id"]),
                "master_cpd_id": int(srow["master_cpd_id"]),
                "ModelID": str(srow["ModelID"]),
                "culture_media": str(srow["culture_media"]),
                "run_id": str(srow["run_id"]),
                "inchikey": str(srow["inchikey"]),
                "drug_idx": int(srow["drug_idx"]),
                "group_id": str(srow["group_id"]),
                "split": str(mrow_t["split"]),
                "context_mode": cmode,
                "n_doses": n_doses,
                "mask_start": m_start,
                "mask_width": m_width,
                "mask_position": MASK_POS_NAMES[int(mrow_t["mask_pos_code"])],
                "ctx_post_rows": self._ctrp_obs_post_rows[ctx_ids].tolist(),
                "tgt_post_rows": self._ctrp_obs_post_rows[tgt_ids].tolist(),
                "tgt_first_well_rows": self._ctrp_obs_first_well[tgt_ids].tolist(),
                "tgt_last_well_rows": self._ctrp_obs_last_well[tgt_ids].tolist(),
                "version": self.manifest["version"],
            }
        raise ValueError(f"unknown task: {task}")

    def get_sample(
        self,
        task: str,
        index: int,
        *,
        direction: int = 0,
        representation: str | None = None,
        context_mode: str | None = None,
    ) -> dict[str, Any]:
        return {
            "inputs": self.get_prediction_inputs(
                task,
                index,
                direction=direction,
                representation=representation,
                context_mode=context_mode,
            ),
            "targets": self.get_targets(
                task,
                index,
                direction=direction,
                representation=representation,
                context_mode=context_mode,
            ),
            "audit": self.get_audit(
                task,
                index,
                direction=direction,
                representation=representation,
                context_mode=context_mode,
            ),
        }


def collate_samples(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """将同任务的变长样本组合成批，严格分离 pad_mask（批填充）与 valid_mask（有效实测）。

    填充位置与缺测位置在数值张量中置 0.0，同时对应 pad_mask / valid_mask 为 False，
    调用方聚合和损失计算必须严格按对应掩码执行，确保填充与缺测不混同于实测零值。
    """
    if not samples:
        raise ValueError("cannot collate empty sample list")
    tasks = {s["inputs"]["task"] for s in samples}
    if len(tasks) != 1:
        raise ValueError(f"mixed tasks in collate_samples: {tasks}")
    task = next(iter(tasks))
    bsz = len(samples)

    chem_fp = np.stack([s["inputs"]["chem_fp"] for s in samples], axis=0)
    cell_ids = [s["inputs"]["cell_id"] for s in samples]
    sources = [s["inputs"]["source"] for s in samples]

    k_max = max(len(s["inputs"]["context_doses_uM"]) for s in samples)
    m_max = max(len(s["inputs"]["query_doses_uM"]) for s in samples)
    ctx_width = samples[0]["inputs"]["context_obs"].shape[1]

    ctx_doses = np.zeros((bsz, k_max), dtype=np.float32)
    ctx_log10 = np.zeros((bsz, k_max), dtype=np.float32)
    ctx_obs = np.zeros((bsz, k_max, ctx_width), dtype=np.float32)
    ctx_pad_mask = np.zeros((bsz, k_max), dtype=bool)
    ctx_valid_mask = np.zeros((bsz, k_max), dtype=bool)

    q_doses = np.zeros((bsz, m_max), dtype=np.float32)
    q_log10 = np.zeros((bsz, m_max), dtype=np.float32)
    tgt_pad_mask = np.zeros((bsz, m_max), dtype=bool)

    for i, s in enumerate(samples):
        inp = s["inputs"]
        k = len(inp["context_doses_uM"])
        if k > 0:
            ctx_doses[i, :k] = inp["context_doses_uM"]
            ctx_log10[i, :k] = inp["context_log10_doses"]
            valid_c = np.asarray(inp["context_valid_mask"], dtype=bool)
            ctx_pad_mask[i, :k] = True
            ctx_valid_mask[i, :k] = valid_c
            obs_c = np.asarray(inp["context_obs"], dtype=np.float32)
            ctx_obs[i, :k] = np.where(valid_c[:, None], obs_c, 0.0)
        m = len(inp["query_doses_uM"])
        if m > 0:
            q_doses[i, :m] = inp["query_doses_uM"]
            q_log10[i, :m] = inp["query_log10_doses"]
            tgt_pad_mask[i, :m] = True

    batch_inputs = {
        "task": task,
        "cell_ids": cell_ids,
        "sources": sources,
        "chem_fp": chem_fp,
        "query_doses_uM": q_doses,
        "query_log10_doses": q_log10,
        "target_pad_mask": tgt_pad_mask,
        "context_doses_uM": ctx_doses,
        "context_log10_doses": ctx_log10,
        "context_obs": ctx_obs,
        "context_pad_mask": ctx_pad_mask,
        "context_valid_mask": ctx_valid_mask,
    }

    if task == "A":
        g_dim = samples[0]["targets"]["target_expr"].shape[1]
        t_expr = np.zeros((bsz, m_max, g_dim), dtype=np.float32)
        t_cnt = np.zeros((bsz, m_max, 1), dtype=np.float32)
        expr_valid = np.zeros((bsz, m_max), dtype=bool)
        cnt_valid = np.zeros((bsz, m_max), dtype=bool)
        for i, s in enumerate(samples):
            tgt = s["targets"]
            m = len(tgt["expr_valid_mask"])
            ev = np.asarray(tgt["expr_valid_mask"], dtype=bool)
            cv = np.asarray(tgt["count_valid_mask"], dtype=bool)
            expr_valid[i, :m] = ev
            cnt_valid[i, :m] = cv
            t_expr[i, :m] = np.where(ev[:, None], tgt["target_expr"], 0.0)
            t_cnt[i, :m] = np.where(cv[:, None], tgt["target_count"], 0.0)
        batch_targets = {
            "target_expr": t_expr,
            "target_count": t_cnt,
            "target_pad_mask": tgt_pad_mask.copy(),
            "expr_valid_mask": expr_valid,
            "expr_score_mask": expr_valid.copy(),
            "count_valid_mask": cnt_valid,
            "count_score_mask": cnt_valid.copy(),
        }
    else:
        tgt_width = samples[0]["targets"]["target_obs"].shape[1]
        t_obs = np.zeros((bsz, m_max, tgt_width), dtype=np.float32)
        t_valid = np.zeros((bsz, m_max), dtype=bool)
        t_score = np.zeros((bsz, m_max), dtype=bool)
        for i, s in enumerate(samples):
            tgt = s["targets"]
            m = len(tgt["target_valid_mask"])
            tv = np.asarray(tgt["target_valid_mask"], dtype=bool)
            ts = np.asarray(tgt["target_score_mask"], dtype=bool)
            t_valid[i, :m] = tv
            t_score[i, :m] = ts
            t_obs[i, :m] = np.where(tv[:, None], tgt["target_obs"], 0.0)
        batch_targets = {
            "target_obs": t_obs,
            "target_pad_mask": tgt_pad_mask.copy(),
            "target_valid_mask": t_valid,
            "target_score_mask": t_score,
        }

    return {
        "inputs": batch_inputs,
        "targets": batch_targets,
        "audit": [s["audit"] for s in samples],
    }
