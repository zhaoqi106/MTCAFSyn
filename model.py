from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv

class NumericFeatureEncoder(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, bottleneck_dim: int, dropout: float) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError('numeric feature input_dim 必须 > 0。')
        self.net = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, bottleneck_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(bottleneck_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())

class DrugAuxEncoder(nn.Module):

    def __init__(self, smiles_input_dim: int, fingerprint_dim: int, hidden_dim: int, smiles_bottleneck_dim: int=256, fingerprint_bottleneck_dim: int=512, dropout: float=0.2) -> None:
        super().__init__()
        self.smiles_encoder = NumericFeatureEncoder(input_dim=smiles_input_dim, hidden_dim=hidden_dim, bottleneck_dim=smiles_bottleneck_dim, dropout=dropout)
        self.fingerprint_encoder = NumericFeatureEncoder(input_dim=fingerprint_dim, hidden_dim=hidden_dim, bottleneck_dim=fingerprint_bottleneck_dim, dropout=dropout)
        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.view_balance = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, smiles: torch.Tensor, fingerprint: torch.Tensor) -> torch.Tensor:
        s = self.smiles_encoder(smiles)
        f = self.fingerprint_encoder(fingerprint)
        w = torch.tanh(self.view_balance)
        return self.fusion_norm(self.dropout(s) * (1.0 + w) + self.dropout(f) * (1.0 - w))

def _flatten_valid_edges(edge_index: torch.Tensor, edge_attr: torch.Tensor, edge_mask: torch.Tensor, n_nodes: int) -> Tuple[torch.Tensor, torch.Tensor]:
    valid = edge_mask.bool()
    batch_id, edge_id = valid.nonzero(as_tuple=True)
    if batch_id.numel() == 0:
        return (torch.empty((2, 0), dtype=torch.long, device=edge_index.device), edge_attr.new_zeros((0, edge_attr.size(-1))))
    src = edge_index[batch_id, 0, edge_id].long()
    dst = edge_index[batch_id, 1, edge_id].long()
    offset = batch_id.long() * int(n_nodes)
    global_edge_index = torch.stack([src + offset, dst + offset], dim=0)
    global_edge_attr = edge_attr[batch_id, edge_id]
    return (global_edge_index, global_edge_attr)

class GINELocalEncoder(nn.Module):

    def __init__(self, hidden_dim: int, edge_dim: int, num_layers: int, mlp_expansion: int, dropout: float, train_eps: bool) -> None:
        super().__init__()
        if edge_dim <= 0:
            raise ValueError('edge_dim 必须 > 0。')
        if num_layers < 0:
            raise ValueError('num_layers 必须 >= 0。')
        if mlp_expansion <= 0:
            raise ValueError('GINE_MLP_EXPANSION 必须 > 0。')
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)
        inner = hidden_dim * int(mlp_expansion)
        for _ in range(num_layers):
            mlp = nn.Sequential(nn.Linear(hidden_dim, inner), nn.ReLU(), nn.Linear(inner, hidden_dim))
            self.convs.append(GINEConv(nn=mlp, eps=0.0, train_eps=bool(train_eps), edge_dim=edge_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, edge_mask: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        if not self.convs:
            return x * node_mask.unsqueeze(-1).to(x.dtype)
        bsz, n_nodes, hidden = x.shape
        pyg_edge_index, pyg_edge_attr = _flatten_valid_edges(edge_index, edge_attr, edge_mask, n_nodes)
        flat = x.reshape(bsz * n_nodes, hidden)
        valid_nodes = node_mask.reshape(-1, 1).to(flat.dtype)
        for conv, norm in zip(self.convs, self.norms):
            update = conv(flat, pyg_edge_index, pyg_edge_attr.to(flat.dtype))
            update = F.relu(update)
            flat = norm(flat + self.dropout(update))
            flat = flat * valid_nodes
        return flat.reshape(bsz, n_nodes, hidden)

class GINEGraphEncoder(nn.Module):

    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int=128, gine_layers: int=3, gine_mlp_expansion: int=2, gine_dropout: float=0.1, gine_train_eps: bool=True) -> None:
        super().__init__()
        self.input_proj = nn.Linear(node_dim, hidden_dim, bias=False)
        self.local_encoder = GINELocalEncoder(hidden_dim=hidden_dim, edge_dim=edge_dim, num_layers=gine_layers, mlp_expansion=gine_mlp_expansion, dropout=gine_dropout, train_eps=gine_train_eps)
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, graph_batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        x = graph_batch['x'].float()
        mask = graph_batch['mask'].bool()
        edge_index = graph_batch['edge_index'].long()
        edge_attr = graph_batch['edge_attr'].float()
        edge_mask = graph_batch['edge_mask'].bool()
        h = self.input_proj(x)
        h = self.local_encoder(h, edge_index, edge_attr, edge_mask, mask)
        h = self.output_norm(h)
        h = h * mask.unsqueeze(-1).to(h.dtype)
        return (h, mask)

class DrugEncoder(nn.Module):

    def __init__(self, node_dim: int, edge_dim: int, smiles_input_dim: int, fingerprint_dim: int, hidden_dim: int=128, gine_layers: int=3, gine_mlp_expansion: int=2, gine_dropout: float=0.1, gine_train_eps: bool=True, max_nodes: int=114, smiles_bottleneck_dim: int=256, fingerprint_bottleneck_dim: int=512, aux_dropout: float=0.2) -> None:
        super().__init__()
        self.max_nodes = int(max_nodes)
        self.graph_encoder = GINEGraphEncoder(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim, gine_layers=gine_layers, gine_mlp_expansion=gine_mlp_expansion, gine_dropout=gine_dropout, gine_train_eps=gine_train_eps)
        self.aux_encoder = DrugAuxEncoder(smiles_input_dim=smiles_input_dim, fingerprint_dim=fingerprint_dim, hidden_dim=hidden_dim, smiles_bottleneck_dim=smiles_bottleneck_dim, fingerprint_bottleneck_dim=fingerprint_bottleneck_dim, dropout=aux_dropout)
        self.view_fusion_norm = nn.LayerNorm(hidden_dim)
        self.aux_dropout = nn.Dropout(aux_dropout)

    def forward(self, graph_batch: Dict[str, torch.Tensor], smiles: torch.Tensor, fingerprint: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dense, mask = self.graph_encoder(graph_batch)
        if dense.size(1) > self.max_nodes:
            raise RuntimeError(f'当前 batch 药物 token 数 {dense.size(1)} 超过全局上限 {self.max_nodes}。')
        aux = self.aux_encoder(smiles, fingerprint)
        dense = self.view_fusion_norm(dense + self.aux_dropout(aux).unsqueeze(1))
        dense = dense * mask.unsqueeze(-1).to(dense.dtype)
        return (dense, mask)

class SensitivityFiLM(nn.Module):

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.gamma_beta = nn.Embedding(2, hidden_dim * 2)
        nn.init.zeros_(self.gamma_beta.weight)

    def forward(self, x: torch.Tensor, sensitivity: torch.Tensor) -> torch.Tensor:
        labels = sensitivity.long()
        if ((labels < 0) | (labels > 1)).any():
            raise ValueError('敏感性标签必须是 0/1。')
        params = self.gamma_beta(labels)
        gamma, beta = params.chunk(2, dim=-1)
        return x * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)

class CellCNN(nn.Module):
    INPUT_CHANNELS = 6

    def __init__(self, hidden_dim: int=128, dropout: float=0.2, output_tokens: int=126) -> None:
        super().__init__()
        self.output_tokens = int(output_tokens)
        self.conv = nn.Sequential(nn.Conv1d(self.INPUT_CHANNELS, 8, kernel_size=8), nn.ReLU(), nn.Dropout(dropout), nn.MaxPool1d(2), nn.Conv1d(8, 16, kernel_size=8), nn.ReLU(), nn.Dropout(dropout), nn.MaxPool1d(2), nn.Conv1d(16, 32, kernel_size=8), nn.ReLU(), nn.MaxPool1d(2))
        self.adaptive_pool = nn.AdaptiveMaxPool1d(self.output_tokens)
        self.proj = nn.Linear(32, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.size(-1) != self.INPUT_CHANNELS:
            raise ValueError(f'细胞系输入应为 [batch, genes, {self.INPUT_CHANNELS}]，实际形状为 {tuple(x.shape)}。')
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = self.adaptive_pool(x)
        x = x.transpose(1, 2)
        return self.proj(x)

class CellEncoder(nn.Module):

    def __init__(self, hidden_dim: int=128, transformer_heads: int=8, hidden_dropout: float=0.1, cnn_dropout: float=0.2, cell_tokens: int=126) -> None:
        super().__init__()
        self.cnn = CellCNN(hidden_dim=hidden_dim, dropout=cnn_dropout, output_tokens=cell_tokens)
        layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=transformer_heads, dim_feedforward=hidden_dim * 2, dropout=hidden_dropout, activation='relu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=1)

    def forward(self, cell: torch.Tensor) -> torch.Tensor:
        return self.transformer(self.cnn(cell))

class TuckerTriLinearAttention(nn.Module):

    def __init__(self, input_dim: int=128, h_dim: int=64, rank: int=4, glimpse: int=2, tucker_dropout_cell: float=0.5, tucker_dropout_drug: float=0.2) -> None:
        super().__init__()
        if h_dim % rank != 0:
            raise ValueError('h_dim 必须能被 rank 整除。')
        self.rank = rank
        self.glimpse = glimpse
        self.sub_dim = h_dim // rank
        self.cell_tucker = nn.Sequential(nn.Dropout(tucker_dropout_cell), nn.Linear(input_dim, h_dim), nn.ReLU())
        self.drug_tucker = nn.Sequential(nn.Dropout(tucker_dropout_drug), nn.Linear(input_dim, h_dim), nn.ReLU())
        self.cell_factors = nn.ModuleList([nn.Sequential(nn.Dropout(tucker_dropout_cell), nn.Linear(h_dim, self.sub_dim), nn.ReLU()) for _ in range(rank)])
        self.drug_factors = nn.ModuleList([nn.Sequential(nn.Dropout(tucker_dropout_drug), nn.Linear(h_dim, self.sub_dim), nn.ReLU()) for _ in range(rank)])
        self.cores = nn.Parameter(torch.randn(rank, self.sub_dim, self.sub_dim, self.sub_dim, glimpse) * 0.02)
        self.rank_weight = nn.Parameter(torch.zeros(rank))
        self.log_temperature = nn.Parameter(torch.zeros(glimpse))

    def forward(self, cell: torch.Tensor, drug_a: torch.Tensor, drug_b: torch.Tensor, drug_a_mask: Optional[torch.Tensor]=None, drug_b_mask: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c0 = self.cell_tucker(cell)
        a0 = self.drug_tucker(drug_a)
        b0 = self.drug_tucker(drug_b)
        scores = None
        for r in range(self.rank):
            c = self.cell_factors[r](c0)
            a = self.drug_factors[r](a0)
            b = self.drug_factors[r](b0)
            t = torch.einsum('bci,ijkg->bcjkg', c, self.cores[r])
            t = torch.einsum('bcjkg,baj->bcakg', t, a)
            sr = torch.einsum('bcakg,bek->bcaeg', t, b)
            sr = sr * (1.0 + 0.1 * torch.tanh(self.rank_weight[r]))
            scores = sr if scores is None else scores + sr
        scores = scores / self.log_temperature.exp().view(1, 1, 1, 1, -1)
        min_value = torch.finfo(scores.dtype).min
        if drug_a_mask is not None:
            scores = scores.masked_fill(~drug_a_mask[:, None, :, None, None], min_value)
        if drug_b_mask is not None:
            scores = scores.masked_fill(~drug_b_mask[:, None, None, :, None], min_value)
        bsz, nc, na, nb, g = scores.shape
        attn = torch.softmax(scores.reshape(bsz, nc * na * nb, g), dim=1)
        attn = attn.reshape(bsz, nc, na, nb, g)
        return (attn.sum(dim=3), attn.sum(dim=2), attn.sum(dim=1))

class TriLinearContextualFusion(nn.Module):

    def __init__(self, input_dim: int=128, context_dim: int=64, glimpse: int=2, dropout: float=0.5) -> None:
        super().__init__()
        self.glimpse = glimpse
        self.context_dim = context_dim
        self.cell_proj = nn.Linear(input_dim, context_dim)
        self.drug_a_proj = nn.Linear(input_dim, context_dim)
        self.drug_b_proj = nn.Linear(input_dim, context_dim)
        self.cell_update = nn.Linear(glimpse * context_dim, input_dim)
        self.drug_a_update = nn.Linear(glimpse * context_dim, input_dim)
        self.drug_b_update = nn.Linear(glimpse * context_dim, input_dim)
        self.dropout = nn.Dropout(dropout)
        self.cell_gain = nn.Parameter(torch.zeros(input_dim))
        self.drug_a_gain = nn.Parameter(torch.zeros(input_dim))
        self.drug_b_gain = nn.Parameter(torch.zeros(input_dim))

    def forward(self, marginals: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], cell: torch.Tensor, drug_a: torch.Tensor, drug_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_ca, m_cb, m_ab = marginals
        c = self.cell_proj(cell)
        a = self.drug_a_proj(drug_a)
        b = self.drug_b_proj(drug_b)
        zc = torch.einsum('bcag,bak->bckg', m_ca, a) + torch.einsum('bceg,bek->bckg', m_cb, b)
        za = torch.einsum('bcag,bck->bakg', m_ca, c) + torch.einsum('baeg,bek->bakg', m_ab, b)
        zb = torch.einsum('bceg,bck->bekg', m_cb, c) + torch.einsum('baeg,bak->bekg', m_ab, a)

        def flat(x: torch.Tensor) -> torch.Tensor:
            return x.permute(0, 1, 3, 2).contiguous().flatten(start_dim=2)
        dc = self.cell_update(flat(zc)) * (1.0 + 0.1 * torch.tanh(self.cell_gain))
        da = self.drug_a_update(flat(za)) * (1.0 + 0.1 * torch.tanh(self.drug_a_gain))
        db = self.drug_b_update(flat(zb)) * (1.0 + 0.1 * torch.tanh(self.drug_b_gain))
        return (cell + self.dropout(dc), drug_a + self.dropout(da), drug_b + self.dropout(db))

class TCAF(nn.Module):

    def __init__(self, input_dim: int=128, h_dim: int=64, rank: int=4, glimpse: int=2, context_dim: int=64, tucker_dropout_cell: float=0.5, tucker_dropout_drug: float=0.2, fusion_dropout: float=0.5) -> None:
        super().__init__()
        self.attention = TuckerTriLinearAttention(input_dim=input_dim, h_dim=h_dim, rank=rank, glimpse=glimpse, tucker_dropout_cell=tucker_dropout_cell, tucker_dropout_drug=tucker_dropout_drug)
        self.fusion = TriLinearContextualFusion(input_dim=input_dim, context_dim=context_dim, glimpse=glimpse, dropout=fusion_dropout)

    def forward(self, cell, drug_a, drug_b, drug_a_mask=None, drug_b_mask=None):
        marginals = self.attention(cell, drug_a, drug_b, drug_a_mask, drug_b_mask)
        return self.fusion(marginals, cell, drug_a, drug_b)

class CellResidualAdapter(nn.Module):

    def __init__(self, hidden_dim: int, kernel_size: int=3, dropout: float=0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.depthwise = nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size // 2, groups=hidden_dim)
        self.pointwise = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x).transpose(1, 2)
        y = F.gelu(self.depthwise(y)).transpose(1, 2)
        y = self.pointwise(y)
        return x + torch.tanh(self.scale) * self.dropout(y)

class SymmetricResidualHead(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int=256, dropout: float=0.1) -> None:
        super().__init__()
        self.cell_proj = nn.Linear(input_dim, hidden_dim)
        self.drug_proj = nn.Linear(input_dim, hidden_dim)
        self.trunk = nn.Sequential(nn.LayerNorm(hidden_dim * 4), nn.Linear(hidden_dim * 4, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.reg = nn.Linear(hidden_dim, 1)

    def forward(self, cell: torch.Tensor, drug_a: torch.Tensor, drug_b: torch.Tensor) -> torch.Tensor:
        c = self.cell_proj(cell)
        a = self.drug_proj(drug_a)
        b = self.drug_proj(drug_b)
        h = self.trunk(torch.cat([c, a + b, torch.abs(a - b), a * b], dim=-1))
        return self.reg(h).squeeze(-1)

class MTCAFSyn(nn.Module):

    def __init__(self, drug_node_dim: int, drug_edge_dim: int, smiles_input_dim: int, fingerprint_dim: int, hidden_dim: int=128, max_drug_nodes: int=114, cell_tokens: int=126, gine_layers: int=2, gine_mlp_expansion: int=2, gine_dropout: float=0.1, gine_train_eps: bool=True, cell_transformer_heads: int=8, hidden_dropout: float=0.1, cnn_dropout: float=0.2, tri_h_dim: int=64, tri_rank: int=4, tri_glimpse: int=2, tri_context_dim: int=64, tri_dropout_cell: float=0.5, tri_dropout_drug: float=0.2, tri_fusion_dropout: float=0.5, modality_fc_dim: int=2560, head_dropout: float=0.2, smiles_bottleneck_dim: int=256, fingerprint_bottleneck_dim: int=512, aux_dropout: float=0.2, cell_adapter_kernel: int=3, cell_adapter_dropout: float=0.1, pair_residual_dim: int=256, pair_residual_dropout: float=0.1) -> None:
        super().__init__()
        self.max_drug_nodes = int(max_drug_nodes)
        self.cell_tokens = int(cell_tokens)
        self.hidden_dim = int(hidden_dim)
        self.drug_encoder = DrugEncoder(node_dim=drug_node_dim, edge_dim=drug_edge_dim, smiles_input_dim=smiles_input_dim, fingerprint_dim=fingerprint_dim, hidden_dim=hidden_dim, gine_layers=gine_layers, gine_mlp_expansion=gine_mlp_expansion, gine_dropout=gine_dropout, gine_train_eps=gine_train_eps, max_nodes=max_drug_nodes, smiles_bottleneck_dim=smiles_bottleneck_dim, fingerprint_bottleneck_dim=fingerprint_bottleneck_dim, aux_dropout=aux_dropout)
        self.sensitivity_film = SensitivityFiLM(hidden_dim)
        self.cell_encoder = CellEncoder(hidden_dim=hidden_dim, transformer_heads=cell_transformer_heads, hidden_dropout=hidden_dropout, cnn_dropout=cnn_dropout, cell_tokens=cell_tokens)
        self.tcaf = TCAF(input_dim=hidden_dim, h_dim=tri_h_dim, rank=tri_rank, glimpse=tri_glimpse, context_dim=tri_context_dim, tucker_dropout_cell=tri_dropout_cell, tucker_dropout_drug=tri_dropout_drug, fusion_dropout=tri_fusion_dropout)
        self.cell_fc = nn.Sequential(nn.Linear(cell_tokens * hidden_dim, modality_fc_dim), nn.ReLU(), nn.Dropout(head_dropout))
        self.drug_fc = nn.Sequential(nn.Linear(max_drug_nodes * hidden_dim, modality_fc_dim), nn.ReLU(), nn.Dropout(head_dropout))
        fused_dim = modality_fc_dim * 3
        self.regressor = nn.Sequential(nn.Linear(fused_dim, 256 * 20), nn.ReLU(), nn.Dropout(head_dropout), nn.Linear(256 * 20, 256 * 10), nn.ReLU(), nn.Dropout(head_dropout), nn.Linear(256 * 10, 1))
        self.cell_adapter = CellResidualAdapter(hidden_dim=hidden_dim, kernel_size=cell_adapter_kernel, dropout=cell_adapter_dropout)
        self.symmetric_residual = SymmetricResidualHead(input_dim=modality_fc_dim, hidden_dim=pair_residual_dim, dropout=pair_residual_dropout)
        self.reset_parameters()
        nn.init.zeros_(self.sensitivity_film.gamma_beta.weight)
        nn.init.zeros_(self.cell_adapter.scale)
        nn.init.zeros_(self.symmetric_residual.reg.weight)
        nn.init.zeros_(self.symmetric_residual.reg.bias)

    def reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_normal_(m.weight)
                if getattr(m, 'bias', None) is not None:
                    nn.init.zeros_(m.bias)

    def _pad_to_global_drug_length(self, x: torch.Tensor) -> torch.Tensor:
        current = x.size(1)
        if current > self.max_drug_nodes:
            raise RuntimeError(f'当前药物 token 数 {current} 超过全局上限 {self.max_drug_nodes}。')
        if current == self.max_drug_nodes:
            return x
        return F.pad(x, (0, 0, 0, self.max_drug_nodes - current), value=0.0)

    @staticmethod
    def _swap_drug_order(batch):
        swapped = dict(batch)
        swap_pairs = (('drug_a', 'drug_b'), ('smiles_a', 'smiles_b'), ('fingerprint_a', 'fingerprint_b'), ('sensitivity_a', 'sensitivity_b'))
        for key_a, key_b in swap_pairs:
            if key_a not in batch or key_b not in batch:
                raise KeyError(f'药物交换预测需要 batch 同时包含 {key_a!r} 和 {key_b!r}。')
            swapped[key_a] = batch[key_b]
            swapped[key_b] = batch[key_a]
        return swapped

    def _forward_once(self, batch) -> Dict[str, torch.Tensor]:
        drug_a, mask_a = self.drug_encoder(batch['drug_a'], batch['smiles_a'], batch['fingerprint_a'])
        drug_b, mask_b = self.drug_encoder(batch['drug_b'], batch['smiles_b'], batch['fingerprint_b'])
        drug_a = self.sensitivity_film(drug_a, batch['sensitivity_a'])
        drug_b = self.sensitivity_film(drug_b, batch['sensitivity_b'])
        drug_a = drug_a * mask_a.unsqueeze(-1).to(drug_a.dtype)
        drug_b = drug_b * mask_b.unsqueeze(-1).to(drug_b.dtype)
        cell = self.cell_adapter(self.cell_encoder(batch['cell']))
        if cell.shape[1] != self.cell_tokens:
            raise RuntimeError(f'Cell CNN 输出 token 数应为 {self.cell_tokens}，实际 {cell.shape[1]}。')
        cell, drug_a, drug_b = self.tcaf(cell, drug_a, drug_b, mask_a, mask_b)
        drug_a = drug_a * mask_a.unsqueeze(-1).to(drug_a.dtype)
        drug_b = drug_b * mask_b.unsqueeze(-1).to(drug_b.dtype)
        drug_a = self._pad_to_global_drug_length(drug_a)
        drug_b = self._pad_to_global_drug_length(drug_b)
        cell_vec = self.cell_fc(cell.flatten(start_dim=1))
        drug_a_vec = self.drug_fc(drug_a.flatten(start_dim=1))
        drug_b_vec = self.drug_fc(drug_b.flatten(start_dim=1))
        fused = torch.cat([cell_vec, drug_a_vec, drug_b_vec], dim=1)
        reg_delta = self.symmetric_residual(cell_vec, drug_a_vec, drug_b_vec)
        return {'regression': self.regressor(fused).squeeze(-1) + reg_delta}

    def forward(self, batch) -> Dict[str, torch.Tensor]:
        out_ab = self._forward_once(batch)
        swapped_batch = self._swap_drug_order(batch)
        out_ba = self._forward_once(swapped_batch)
        return {'regression': 0.5 * (out_ab['regression'] + out_ba['regression'])}
