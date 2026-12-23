"""B 为批量大小。每个 token 的宽度为 128，预测器内部降为 64。"""
import torch
from torch import nn


def transformer(width):
    return nn.TransformerEncoderLayer(width, nhead=4, dim_feedforward=2 * width,
                                      dropout=0, activation="gelu", batch_first=True,
                                      norm_first=True)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.drug = nn.Sequential(nn.Linear(3072, 512), nn.GELU(), nn.Linear(512, 4 * 128))
        self.dose = nn.Sequential(nn.Linear(1, 8), nn.GELU(), nn.Linear(8, 256))
        self.gene_id = nn.Embedding(978, 128)
        self.value = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 128))
        self.layers = nn.Sequential(transformer(128), transformer(128), nn.LayerNorm(128))

    def conditions(self, fp, dose, masks=None):
        drug = self.drug(fp).reshape(-1, 4, 128)
        film = self.dose(dose.log10()[:, None])
        if masks is not None:
            hide_drug, hide_dose = masks
            # 在融合前遮盖整条分支。只遮结构时保留剂量的平移，遮剂量时 FiLM 退化为恒等映射。
            drug = drug.masked_fill(hide_drug[:, None, None], 0)
            film = film.masked_fill(hide_dose[:, None], 0)
        # FiLM 对四个药物 token 共享一套剂量相关的缩放和平移。
        scale, shift = film.chunk(2, dim=-1)
        return drug * (1 + scale[:, None, :]) + shift[:, None, :]

    def genes(self, y, ids):
        values = y[:, ids, None]  # [B, 基因数, 1]
        return self.gene_id(ids) + self.value(values)

    def forward(self, fp, dose, y=None, visible=None, masks=None):
        tokens = self.conditions(fp, dose, masks)
        if y is not None:
            tokens = torch.cat([tokens, self.genes(y, visible)], dim=1)
        return self.layers(tokens)


class Predictor(nn.Module):
    def __init__(self, predict_conditions=False):
        super().__init__()
        self.project = nn.Linear(128, 64)
        self.query = nn.Embedding(978, 64)
        self.attention = transformer(64)
        self.output = nn.Linear(64, 128)
        # 新增四个查询仅表示条件位置，不携带药物或剂量真值。
        # CPU 上初始化新增参数时保留原来的随机数序列，避免改变基因遮盖和微调头初值。
        with torch.random.fork_rng(devices=[]):
            self.condition_query = nn.Embedding(4, 64) if predict_conditions else None

    def forward(self, context, hidden):
        # 隐藏位置只有基因编号，没有表达值。只取追加查询位置的输出。
        queries = self.query(hidden)
        if self.condition_query is not None:
            queries = torch.cat([queries, self.condition_query.weight], dim=0)
        queries = queries.expand(context.size(0), -1, -1)
        tokens = torch.cat([self.project(context), queries], dim=1)
        return self.output(self.attention(tokens)[:, context.size(1):])


class ResponseModel(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(4 * 128, 978)

    def forward(self, fp, dose):
        tokens = self.encoder(fp, dose)  # 给药前只能看到 4 个条件 token
        return self.head(tokens.flatten(1))
