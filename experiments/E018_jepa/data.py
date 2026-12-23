"""MCF7，24 h。平台的 delta = Level 3 处理孔表达 − 同池 DMSO 的逐基因中位数。"""
import json
from logging import info
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load_data(root, cfg, platform):
    info("[数据] 校验并读取 E016 划分")
    meta = json.loads((root / cfg["plan"]).read_text())
    path = Path(meta["artifacts"]["plan_parquet"]["path"])
    if not meta["completed"] or platform.sha256_file(path) != cfg["plan_sha256"]:
        raise ValueError("划分文件与 E016 不一致")
    plan = pd.read_parquet(path)
    if plan.groupby("group_id").role.nunique().max() != 1:
        raise ValueError("同一化学组跨集合出现")

    pre = plan[plan.role == "pretrain"].reset_index(drop=True)
    train = plan[(plan.role == "tune") & (plan["rank"] <= cfg["budget"])]
    val = plan[plan.role == "val"]
    rows = pd.concat([pre, train, val])
    ids = np.unique(rows[["obs_id_a", "obs_id_b"]].to_numpy().astype(str))

    info("[数据] 化学组数  预训练=%d  微调=%d  验证=%d，正在校验数据版本",
         pre.group_id.nunique(), train.group_id.nunique(), val.group_id.nunique())
    with platform.Stage3Dataset(root / cfg["release"]) as ds:
        if ds.manifest_sha256 != cfg["manifest_sha256"]:
            raise ValueError("数据版本不匹配")
        obs = ds.lincs_obs.set_index(ds.lincs_obs.obs_id.astype(str)).loc[ids]
        # 按磁盘行号分块读取，再写回原来的观测位置。
        info("[数据] 读取 Level 3 并扣除 DMSO 对照，共 %d 个孔 × 978 个基因", len(ids))
        delta = torch.empty(len(ids), 978, dtype=torch.float32)
        order = np.argsort(obs.matrix_row.to_numpy())
        for start in range(0, len(ids), 2000):
            idx = order[start:start + 2000]
            block = obs.iloc[idx]
            values = ds.lincs_store.get_delta(block.matrix_row.to_numpy(), block.pool.to_numpy())
            delta[idx] = torch.as_tensor(values, dtype=torch.float32)
            done = start + len(idx)
            info("[数据] 表达读取 %d/%d  %.1f%%", done, len(ids), 100 * done / len(ids))
        drugs = rows[["drug_idx", "inchikey"]].drop_duplicates()
        info("[数据] 读取 %d 个分子指纹", len(drugs))
        fp = {i: torch.tensor(ds._chem_fp(i, k), dtype=torch.float32)
              for i, k in drugs.itertuples(index=False, name=None)}
        genes = np.asarray(ds.genes_entrez)

    if not torch.isfinite(delta).all() or delta.shape != (len(ids), 978):
        raise ValueError("表达矩阵异常")
    index = pd.Series(np.arange(len(ids)), index=ids)
    pre = pre.assign(a=index.loc[pre.obs_id_a.astype(str)].values,
                     b=index.loc[pre.obs_id_b.astype(str)].values)

    def panel(pairs):
        # 一个孔可能出现在多个跨板对中。下游按条件去重，每个孔只算一次。
        keys = ["group_id", "inchikey", "dose"]
        records = []
        for key, block in pairs.groupby(keys):
            unique = np.unique(block[["obs_id_a", "obs_id_b"]].to_numpy().astype(str))
            y = delta[index.loc[unique].values].double().mean(0).float()
            records.append((*key, fp[block.drug_idx.iloc[0]], y))
        group, drug, dose, x, y = zip(*records)
        frame = pd.DataFrame({"group": group, "dose": dose})
        # 每组等权，组内各剂量等权，同剂量内各结构等权。
        n_dose = frame.groupby("group").dose.transform("nunique")
        n_drug = frame.groupby(["group", "dose"]).group.transform("size")
        weight = torch.tensor((1 / (n_dose * n_drug)).values, dtype=torch.float32)
        return dict(fp=torch.stack(x), dose=torch.tensor(np.array(dose, np.float32)),
                    y=torch.stack(y), weight=weight, group=np.array(group), drug=np.array(drug))

    info("[数据] 去重实测孔，按药物和剂量聚合响应")
    return (pre, fp, delta), panel(train), panel(val), genes


def pretrain_batches(data, batch_size, steps, rng):
    pairs, fp, delta = data
    # 按每档化学组数的平方根分配名额。16 个样本中低剂量 5 个，高剂量 11 个。
    groups = [list(block.groupby("group_id").groups.values())
              for _, block in pairs.groupby("dose")]
    weights = np.sqrt([len(g) for g in groups])
    low = round(batch_size * weights[0] / weights.sum())
    info("[采样] 平方根分配  低剂量=%d  高剂量=%d", low, batch_size - low)
    for _ in range(steps):
        indices = []
        for pool, count in zip(groups, [low, batch_size - low]):
            chosen = rng.choice(len(pool), count, replace=False)
            indices.extend(rng.choice(pool[i]) for i in chosen)
        batch = pairs.iloc[indices]
        x = torch.stack([fp[i] for i in batch.drug_idx])
        dose = torch.tensor(batch.dose.to_numpy(np.float32))
        # 每对随机选一端，学生和教师读取同一个孔。
        side = rng.integers(2, size=batch_size)
        idx = batch[["a", "b"]].to_numpy()[np.arange(batch_size), side]
        yield x, dose, delta[idx]


def group_batches(group, batch_size, rng):
    groups = list(pd.Series(group).groupby(group).indices.values())
    order = rng.permutation(len(groups))
    for start in range(0, len(groups), batch_size):
        yield np.concatenate([groups[i] for i in order[start:start + batch_size]])
