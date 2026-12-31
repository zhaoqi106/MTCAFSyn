import math
import os
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torch_geometric.data import Data

def _canonical_id(value: Any) -> str:
    if isinstance(value, bytes):
        value = value.decode('utf-8')
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)) and np.isfinite(value) and float(value).is_integer():
        return str(int(value))
    text = str(value).strip()
    if re.fullmatch('[-+]?\\d+\\.0+', text):
        return text.split('.')[0]
    return text

def _id_candidates(value: Any) -> List[Any]:
    canonical = _canonical_id(value)
    out: List[Any] = [value, canonical]
    try:
        out.append(int(canonical))
    except Exception:
        pass
    try:
        out.append(float(canonical))
    except Exception:
        pass
    unique: List[Any] = []
    for item in out:
        if item not in unique:
            unique.append(item)
    return unique

def _gene_alias(name: Any) -> str:
    s = str(name).strip()
    s = re.sub('\\s*\\([^)]*\\)\\s*$', '', s)
    s = re.sub('\\s+', ' ', s)
    return s.upper()

def _build_gene_index(columns: Sequence[Any], source_name: str) -> Tuple[List[str], Dict[str, int]]:
    keys: List[str] = []
    index: Dict[str, int] = {}
    duplicates: List[str] = []
    for i, col in enumerate(columns):
        key = _gene_alias(col)
        if not key:
            raise ValueError(f'{source_name} 中存在空基因名列（列索引 {i}）。')
        if key in index:
            duplicates.append(str(col))
        else:
            index[key] = i
            keys.append(key)
    if duplicates:
        preview = ', '.join(duplicates[:20])
        raise ValueError(f'{source_name} 在标准化基因名后存在 {len(duplicates)} 个重复列。前 20 个: {preview}。为避免静默丢失特征，请先处理重复列。')
    return (keys, index)

def _numeric_matrix(df: pd.DataFrame, source_name: str) -> np.ndarray:
    numeric = df.apply(pd.to_numeric, errors='coerce')
    values = numeric.to_numpy(dtype=np.float32, copy=True)
    finite = np.isfinite(values)
    if not finite.all():
        row, col = np.argwhere(~finite)[0]
        raise ValueError(f'{source_name} 含 NaN/Inf/非数值。首个异常位置：数据行 {row}, 列 {df.columns[col]!r}。')
    return values

class CellFeatureStore:

    def __init__(self, expression_path: str, mutation_path: str, cnv_path: str, dtype: torch.dtype=torch.float32) -> None:
        exp = pd.read_csv(expression_path)
        mut = pd.read_csv(mutation_path)
        cnv = pd.read_csv(cnv_path)
        if exp.shape[1] < 2:
            raise ValueError('expression.csv 至少需要 2 列：cell-line id + gene features。')
        if mut.shape[1] < 1:
            raise ValueError('mutation.csv 没有基因特征列。')
        if cnv.shape[1] < 1:
            raise ValueError('CNV.csv 没有基因特征列。')
        exp_columns = list(exp.columns[1:])
        mut_columns = list(mut.columns)
        cnv_columns = list(cnv.columns)
        exp_keys, _ = _build_gene_index(exp_columns, 'expression.csv')
        mut_keys, _ = _build_gene_index(mut_columns, 'mutation.csv')
        cnv_keys, _ = _build_gene_index(cnv_columns, 'CNV.csv')
        union_keys: List[str] = []
        seen = set()
        for key in exp_keys + mut_keys + cnv_keys:
            if key not in seen:
                union_keys.append(key)
                seen.add(key)
        union_index = {key: i for i, key in enumerate(union_keys)}
        exp_values = _numeric_matrix(exp.iloc[:, 1:], 'expression.csv')
        mut_values = _numeric_matrix(mut, 'mutation.csv')
        cnv_values = _numeric_matrix(cnv, 'CNV.csv')
        exp_union_idx = np.asarray([union_index[k] for k in exp_keys], dtype=np.int64)
        mut_union_idx = np.asarray([union_index[k] for k in mut_keys], dtype=np.int64)
        cnv_union_idx = np.asarray([union_index[k] for k in cnv_keys], dtype=np.int64)
        cell_ids = exp.iloc[:, 0].tolist()
        numeric_ids: List[int] = []
        for cell_id in cell_ids:
            cid = _canonical_id(cell_id)
            try:
                numeric_ids.append(int(cid))
            except Exception as exc:
                raise ValueError(f'expression.csv 的 cell-line id={cell_id!r} 不是整数，但 mutation.csv/CNV.csv 按数据行与 cell ID 对应。') from exc
        n_mut = len(mut_values)
        n_cnv = len(cnv_values)
        direct_ok = all((0 <= i < n_mut and 0 <= i < n_cnv for i in numeric_ids))
        minus_one_ok = all((0 <= i - 1 < n_mut and 0 <= i - 1 < n_cnv for i in numeric_ids))
        row_offset = 0 if direct_ok else 1 if minus_one_ok else None
        if row_offset is None:
            raise IndexError(f'expression.csv 中的 cell-line ID 无法映射到 mutation.csv/CNV.csv 数据行。ID 范围={min(numeric_ids)}..{max(numeric_ids)}, mutation 行数={n_mut}, CNV 行数={n_cnv}。')
        self.num_genes = len(union_keys)
        self.gene_keys = union_keys
        self._features: Dict[str, torch.Tensor] = {}
        template = np.zeros((self.num_genes, 6), dtype=np.float32)
        template[exp_union_idx, 3] = 1.0
        template[mut_union_idx, 4] = 1.0
        template[cnv_union_idx, 5] = 1.0
        for exp_row, (cell_id, numeric_id) in enumerate(zip(cell_ids, numeric_ids)):
            omics_row = numeric_id - row_offset
            feat = template.copy()
            feat[exp_union_idx, 0] = exp_values[exp_row]
            feat[mut_union_idx, 1] = mut_values[omics_row]
            feat[cnv_union_idx, 2] = cnv_values[omics_row]
            self._features[_canonical_id(cell_id)] = torch.from_numpy(feat).to(dtype=dtype)

    def get(self, cell_id: Any) -> torch.Tensor:
        cid = _canonical_id(cell_id)
        if cid not in self._features:
            raise KeyError(f'expression.csv 中找不到 cell-line id={cell_id!r}。')
        return self._features[cid]

    def build_bank(self, cell_ids: Sequence[Any]) -> Tuple[torch.Tensor, Dict[str, int]]:
        ordered: List[str] = []
        seen = set()
        for cell_id in cell_ids:
            cid = _canonical_id(cell_id)
            if cid not in seen:
                if cid not in self._features:
                    raise KeyError(f'expression.csv 中找不到 cell-line id={cell_id!r}。')
                ordered.append(cid)
                seen.add(cid)
        if not ordered:
            raise ValueError('train/val/test 中没有 cell-line ID。')
        mapping = {cid: i for i, cid in enumerate(ordered)}
        bank = torch.stack([self._features[cid] for cid in ordered], dim=0).contiguous()
        return (bank, mapping)

def _unwrap_npy(path: str) -> Any:
    obj = np.load(path, allow_pickle=True)
    if isinstance(obj, np.ndarray) and obj.shape == ():
        return obj.item()
    return obj

def _clone_pyg_data_for_model(entry: Any) -> Data:
    if not isinstance(entry, Data):
        raise TypeError('graph1.npy 中的每个图对象都应为 torch_geometric.data.Data。')
    if entry.x is None or entry.edge_index is None or getattr(entry, 'edge_attr', None) is None:
        raise ValueError('graph1.npy 中的 PyG Data 必须包含 x、edge_index 与 edge_attr。')
    if entry.x.ndim != 2:
        raise ValueError(f'graph1.npy 的 x 必须为 [N,F]，实际 {tuple(entry.x.shape)}。')
    if entry.edge_index.ndim != 2 or entry.edge_index.size(0) != 2:
        raise ValueError(f'graph1.npy 的 edge_index 必须为 [2,E]，实际 {tuple(entry.edge_index.shape)}。')
    if entry.edge_attr.ndim != 2:
        raise ValueError(f'graph1.npy 的 edge_attr 必须为 [E,F_e]，实际 {tuple(entry.edge_attr.shape)}。')
    if entry.edge_attr.size(0) != entry.edge_index.size(1):
        raise ValueError('graph1.npy 中 edge_attr 的行数必须与 edge_index 的边数一致。')
    if entry.edge_attr.size(1) != 12:
        raise ValueError(f'graph1.npy 的边特征应为 12 维，实际为 {entry.edge_attr.size(1)} 维。')
    if not torch.isfinite(entry.x).all():
        raise ValueError('graph1.npy 的节点特征 x 中存在 NaN/Inf。')
    if not torch.isfinite(entry.edge_attr).all():
        raise ValueError('graph1.npy 的边特征 edge_attr 中存在 NaN/Inf。')
    return Data(x=entry.x.detach().clone().float().contiguous(), edge_index=entry.edge_index.detach().clone().long().contiguous(), edge_attr=entry.edge_attr.detach().clone().float().contiguous())

class DrugGraphStore:

    def __init__(self, graph_path: str, drug_id_path: str, max_nodes: Optional[int]=None) -> None:
        if not os.path.isfile(graph_path):
            raise FileNotFoundError(f'找不到预先生成的 graph1.npy：{graph_path}')
        self.graph_path = graph_path
        self.graphs_obj = _unwrap_npy(graph_path)
        self.drug_map_obj = _unwrap_npy(drug_id_path)
        self.max_nodes = None if max_nodes is None else int(max_nodes)
        self._cache: Dict[str, Data] = {}
        self.node_dim: Optional[int] = None
        self.edge_dim: Optional[int] = None
        if not isinstance(self.graphs_obj, dict):
            raise TypeError('graph1.npy 顶层应为 {药物名称: PyG Data} 字典。')
        self._canonical_graph_keys = {_canonical_id(k): k for k in self.graphs_obj.keys()}
        self.alias: Dict[str, List[Any]] = {}
        self._build_aliases(self.drug_map_obj)

    def _add_alias(self, a: Any, b: Any) -> None:
        ca = _canonical_id(a)
        self.alias.setdefault(ca, []).append(b)

    def _build_aliases(self, obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                self._add_alias(k, v)
                self._add_alias(v, k)
        elif isinstance(obj, np.ndarray):
            if obj.ndim == 1:
                for i, v in enumerate(obj.tolist()):
                    self._add_alias(i, v)
                    self._add_alias(v, i)
            elif obj.ndim >= 2 and obj.shape[1] >= 2:
                for row in obj.tolist():
                    self._add_alias(row[0], row[1])
                    self._add_alias(row[1], row[0])
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                if isinstance(v, (list, tuple)) and len(v) >= 2:
                    self._add_alias(v[0], v[1])
                    self._add_alias(v[1], v[0])
                else:
                    self._add_alias(i, v)
                    self._add_alias(v, i)

    def _lookup_graph_entry(self, drug_id: Any) -> Tuple[Any, Any]:
        candidates: List[Any] = []
        for candidate in _id_candidates(drug_id):
            candidates.append(candidate)
            for alias_value in self.alias.get(_canonical_id(candidate), []):
                candidates.extend(_id_candidates(alias_value))
        for candidate in candidates:
            try:
                if candidate in self.graphs_obj:
                    return (candidate, self.graphs_obj[candidate])
            except TypeError:
                pass
        for candidate in candidates:
            cc = _canonical_id(candidate)
            graph_key = self._canonical_graph_keys.get(cc)
            if graph_key is not None:
                return (graph_key, self.graphs_obj[graph_key])
        raise KeyError(f'无法通过 Drugid.npy 在 graph1.npy 中找到 drug id={drug_id!r}。')

    def get(self, drug_id: Any) -> Data:
        key = _canonical_id(drug_id)
        if key not in self._cache:
            graph_key, raw_entry = self._lookup_graph_entry(drug_id)
            data = _clone_pyg_data_for_model(raw_entry)
            if data.x.ndim != 2:
                raise ValueError(f'drug {drug_id!r} 的节点特征 x 必须为 [N,F]，实际 {tuple(data.x.shape)}。')
            if self.max_nodes is not None and data.x.size(0) > self.max_nodes:
                raise ValueError(f'drug {drug_id!r} 含 {data.x.size(0)} 个原子，超过 MAX_DRUG_NODES={self.max_nodes}。程序不会截断分子。')
            if self.node_dim is None:
                self.node_dim = int(data.x.size(1))
            elif int(data.x.size(1)) != self.node_dim:
                raise ValueError(f'分子图节点特征维度不一致：已检测 {self.node_dim}，drug {drug_id!r} 为 {data.x.size(1)}。')
            if self.edge_dim is None:
                self.edge_dim = int(data.edge_attr.size(1))
            elif int(data.edge_attr.size(1)) != self.edge_dim:
                raise ValueError(f'分子图边特征维度不一致：已检测 {self.edge_dim}，drug {drug_id!r} 为 {data.edge_attr.size(1)}。')
            self._cache[key] = data
        return self._cache[key]

    def num_nodes(self, drug_id: Any) -> int:
        return int(self.get(drug_id).x.size(0))

    def resolve_max_nodes(self, drug_ids: Sequence[Any]) -> int:
        unique_ids: List[Any] = []
        seen = set()
        for drug_id in drug_ids:
            cid = _canonical_id(drug_id)
            if cid not in seen:
                unique_ids.append(drug_id)
                seen.add(cid)
        if not unique_ids:
            raise ValueError('train/val/test 中没有药物 ID，无法确定 MAX_DRUG_NODES。')
        required = 0
        largest_drug = None
        for drug_id in unique_ids:
            n = self.num_nodes(drug_id)
            if n > required:
                required = n
                largest_drug = drug_id
        if self.max_nodes is None:
            self.max_nodes = required
        elif self.max_nodes < required:
            raise ValueError(f'MAX_DRUG_NODES={self.max_nodes} 太小；train/val/test 中至少需要 {required}（drug {largest_drug!r}）。')
        return int(self.max_nodes)

    def infer_node_dim(self, drug_ids: Sequence[Any]) -> int:
        for drug_id in drug_ids:
            self.get(drug_id)
            if self.node_dim is not None:
                return self.node_dim
        raise RuntimeError('无法从 graph1.npy 推断药物节点特征维度。')

def _build_alias_lookup(obj: Any) -> Dict[str, List[Any]]:
    alias: Dict[str, List[Any]] = {}

    def add(a: Any, b: Any) -> None:
        alias.setdefault(_canonical_id(a), []).append(b)
    if isinstance(obj, dict):
        for k, v in obj.items():
            add(k, v)
            add(v, k)
    elif isinstance(obj, np.ndarray):
        if obj.ndim == 1:
            for i, v in enumerate(obj.tolist()):
                add(i, v)
                add(v, i)
        elif obj.ndim >= 2 and obj.shape[1] >= 2:
            for row in obj.tolist():
                add(row[0], row[1])
                add(row[1], row[0])
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                add(v[0], v[1])
                add(v[1], v[0])
            else:
                add(i, v)
                add(v, i)
    return alias

def _candidate_identifiers(value: Any, alias: Dict[str, List[Any]]) -> List[Any]:
    candidates: List[Any] = []
    seen = set()

    def add(v: Any) -> None:
        key = (type(v).__name__, str(v))
        if key not in seen:
            candidates.append(v)
            seen.add(key)
    for c in _id_candidates(value):
        add(c)
        for av in alias.get(_canonical_id(c), []):
            for ac in _id_candidates(av):
                add(ac)
    return candidates

def _require_exact_columns(df: pd.DataFrame, expected_first: str, source: str) -> None:
    if df.shape[1] < 2:
        raise ValueError(f'{source} 至少需要 2 列。')
    first = str(df.columns[0]).strip()
    if first != expected_first:
        raise ValueError(f'{source} 固定格式要求第一列表头为 {expected_first!r}，实际为 {first!r}。')

def _validate_smiles_embedding_columns(columns: Sequence[Any]) -> List[Any]:
    feature_cols = list(columns)[1:]
    expected = [f'dim_{i}' for i in range(len(feature_cols))]
    actual = [str(c).strip() for c in feature_cols]
    if actual != expected:
        mismatch = next((i for i, (a, e) in enumerate(zip(actual, expected)) if a != e), None)
        if mismatch is None and len(actual) != len(expected):
            mismatch = min(len(actual), len(expected))
        detail = ''
        if mismatch is not None and mismatch < len(actual):
            detail = f'；第一个不匹配列为 {actual[mismatch]!r}，预期 {expected[mismatch]!r}'
        raise ValueError('SMILES.csv 固定格式要求特征列依次为 dim_0, dim_1, ...，不能包含其它列' + detail + '。')
    return feature_cols

def _validate_fingerprint_columns(columns: Sequence[Any]) -> List[Any]:
    feature_cols = list(columns)[1:]
    expected = [str(i) for i in range(len(feature_cols))]
    actual = [str(c).strip() for c in feature_cols]
    if actual != expected:
        mismatch = next((i for i, (a, e) in enumerate(zip(actual, expected)) if a != e), None)
        detail = ''
        if mismatch is not None:
            detail = f'；第一个不匹配列为 {actual[mismatch]!r}，预期 {expected[mismatch]!r}'
        raise ValueError('fingerprint.csv 固定格式要求特征列依次为 0, 1, 2, ...，不能包含其它列' + detail + '。')
    return feature_cols

class DrugAuxFeatureStore:

    def __init__(self, smiles_path: str, fingerprint_path: str) -> None:
        if not os.path.isfile(smiles_path):
            raise FileNotFoundError(f'找不到 SMILES.csv：{smiles_path}')
        if not os.path.isfile(fingerprint_path):
            raise FileNotFoundError(f'找不到 fingerprint.csv：{fingerprint_path}')
        self.smiles_matrix: Optional[torch.Tensor] = None
        self.fingerprint_rows: Dict[str, torch.Tensor] = {}
        smiles_df = pd.read_csv(smiles_path)
        fp_df = pd.read_csv(fingerprint_path)
        if smiles_df.empty:
            raise ValueError('SMILES.csv 没有数据行。')
        if fp_df.empty:
            raise ValueError('fingerprint.csv 没有数据行。')
        self.smiles_feature_dim = self._load_smiles_embeddings(smiles_df)
        self.fingerprint_dim = self._load_fingerprints(fp_df)

    @staticmethod
    def _insert_unique(mapping: Dict[str, torch.Tensor], key: Any, value: torch.Tensor, source: str) -> None:
        ckey = _canonical_id(key)
        if not ckey:
            raise ValueError(f'{source} 中存在空药物标识。')
        if ckey in mapping:
            if mapping[ckey].shape != value.shape or not torch.equal(mapping[ckey], value):
                raise ValueError(f'{source} 中药物标识 {key!r} 对应多条不同特征。')
            return
        mapping[ckey] = value.float().contiguous()

    def _load_smiles_embeddings(self, df: pd.DataFrame) -> int:
        _require_exact_columns(df, 'Drug_ID', 'SMILES.csv')
        feature_cols = _validate_smiles_embedding_columns(df.columns)
        numeric = df.loc[:, feature_cols].apply(pd.to_numeric, errors='coerce')
        values = numeric.to_numpy(dtype=np.float32, copy=True)
        if not np.isfinite(values).all():
            r, c = np.argwhere(~np.isfinite(values))[0]
            raise ValueError(f'SMILES.csv 数值特征含 NaN/Inf/非数值，首个异常：数据行 {r + 2}, 列 {feature_cols[c]!r}。')
        self.smiles_matrix = torch.from_numpy(values).float().contiguous()
        return len(feature_cols)

    def _load_fingerprints(self, df: pd.DataFrame) -> int:
        _require_exact_columns(df, 'id', 'fingerprint.csv')
        feature_cols = _validate_fingerprint_columns(df.columns)
        numeric = df.loc[:, feature_cols].apply(pd.to_numeric, errors='coerce')
        values = numeric.to_numpy(dtype=np.float32, copy=True)
        if not np.isfinite(values).all():
            r, c = np.argwhere(~np.isfinite(values))[0]
            raise ValueError(f'fingerprint.csv 含 NaN/Inf/非数值，首个异常：数据行 {r + 2}, 列 {feature_cols[c]!r}。')
        if not np.isin(values, [0.0, 1.0]).all():
            r, c = np.argwhere(~np.isin(values, [0.0, 1.0]))[0]
            raise ValueError(f'fingerprint.csv 固定为二值指纹，首个非 0/1 值位于数据行 {r + 2}, 列 {feature_cols[c]!r}: {values[r, c]!r}。')
        keys = df.iloc[:, 0].tolist()
        for i, key in enumerate(keys):
            self._insert_unique(self.fingerprint_rows, key, torch.from_numpy(values[i].copy()), 'fingerprint.csv')
        return len(feature_cols)

    @staticmethod
    def _drug_id_to_row(drug_id: Any) -> int:
        canonical = _canonical_id(drug_id)
        try:
            value = float(canonical)
        except Exception as exc:
            raise KeyError(f'SMILES.csv 按行号直接对应药物 ID，但 drug id={drug_id!r} 不是整数 ID。') from exc
        if not np.isfinite(value) or not float(value).is_integer():
            raise KeyError(f'SMILES.csv 按行号直接对应药物 ID，但 drug id={drug_id!r} 不是整数 ID。')
        row = int(value)
        if row < 0:
            raise KeyError(f'药物 ID 不能为负数：{drug_id!r}。')
        return row

    def _lookup_smiles(self, drug_id: Any) -> torch.Tensor:
        if self.smiles_matrix is None:
            raise RuntimeError('SMILES.csv 特征矩阵尚未初始化。')
        row = self._drug_id_to_row(drug_id)
        if row >= self.smiles_matrix.size(0):
            raise KeyError(f'drug id={drug_id!r} 应读取 SMILES.csv 的第 {row + 2} 行，但文件只有 {self.smiles_matrix.size(0)} 个数据行（可用 ID: 0..{self.smiles_matrix.size(0) - 1}）。')
        return self.smiles_matrix[row]

    def _lookup_fingerprint(self, drug_id: Any) -> torch.Tensor:
        for candidate in _id_candidates(drug_id):
            key = _canonical_id(candidate)
            if key in self.fingerprint_rows:
                return self.fingerprint_rows[key]
        raise KeyError(f'fingerprint.csv 第一列 id 中找不到 train/val/test 的 drug id={drug_id!r}。')

    def build_bank(self, drug_ids: Sequence[Any]) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
        ordered: List[Any] = []
        ordered_keys: List[str] = []
        seen = set()
        for drug_id in drug_ids:
            cid = _canonical_id(drug_id)
            if cid not in seen:
                self._lookup_smiles(drug_id)
                self._lookup_fingerprint(drug_id)
                ordered.append(drug_id)
                ordered_keys.append(cid)
                seen.add(cid)
        if not ordered:
            raise ValueError('train/val/test 中没有药物 ID。')
        mapping = {cid: i for i, cid in enumerate(ordered_keys)}
        smiles_bank = torch.stack([self._lookup_smiles(d) for d in ordered], dim=0).float().contiguous()
        fingerprint_bank = torch.stack([self._lookup_fingerprint(d) for d in ordered], dim=0).float().contiguous()
        return ({'smiles': smiles_bank, 'fingerprint': fingerprint_bank}, mapping)

class DrugCombDataset(Dataset):

    def __init__(self, split_csv: str) -> None:
        df = pd.read_csv(split_csv)
        if df.shape[1] < 7:
            raise ValueError(f'{split_csv} 至少需要 7 列：药物A、药物B、细胞系、协同分数、单药敏感性标签及必要字段。')
        self.drug_a_ids = df.iloc[:, 0].tolist()
        self.drug_b_ids = df.iloc[:, 1].tolist()
        self.cell_ids = df.iloc[:, 2].tolist()
        scores = pd.to_numeric(df.iloc[:, 3], errors='coerce').to_numpy(dtype=np.float32)
        if not np.isfinite(scores).all():
            bad = int(np.argwhere(~np.isfinite(scores))[0, 0])
            raise ValueError(f'{split_csv} 第 {bad + 2} 行协同分数不是有限数值。')
        self.scores = torch.from_numpy(scores).contiguous()
        sens_a = pd.to_numeric(df.iloc[:, 5], errors='coerce').to_numpy(dtype=np.float32)
        sens_b = pd.to_numeric(df.iloc[:, 6], errors='coerce').to_numpy(dtype=np.float32)
        for name, values in (('第6列 drug1 敏感性标签', sens_a), ('第7列 drug2 敏感性标签', sens_b)):
            if not np.isfinite(values).all():
                bad = int(np.argwhere(~np.isfinite(values))[0, 0])
                raise ValueError(f'{split_csv} {name} 第 {bad + 2} 行为空或非数值。')
            if not np.isin(values, [0.0, 1.0]).all():
                bad = int(np.argwhere(~np.isin(values, [0.0, 1.0]))[0, 0])
                raise ValueError(f'{split_csv} {name} 第 {bad + 2} 行不是 0/1。')
        self.sensitivity_a = torch.from_numpy(sens_a).float().contiguous()
        self.sensitivity_b = torch.from_numpy(sens_b).float().contiguous()
        self.cell_indices: Optional[torch.Tensor] = None
        self.drug_a_indices: Optional[torch.Tensor] = None
        self.drug_b_indices: Optional[torch.Tensor] = None
        self.pair_node_counts: Optional[List[Tuple[int, int]]] = None

    def __len__(self) -> int:
        return len(self.scores)

    def set_cell_index_map(self, mapping: Dict[str, int]) -> None:
        idx = [mapping[_canonical_id(x)] for x in self.cell_ids]
        self.cell_indices = torch.tensor(idx, dtype=torch.long)

    def set_drug_index_map(self, mapping: Dict[str, int]) -> None:
        self.drug_a_indices = torch.tensor([mapping[_canonical_id(x)] for x in self.drug_a_ids], dtype=torch.long)
        self.drug_b_indices = torch.tensor([mapping[_canonical_id(x)] for x in self.drug_b_ids], dtype=torch.long)

    def set_pair_node_counts(self, graph_store: DrugGraphStore) -> None:
        unique_ids: Dict[str, int] = {}
        for drug_id in self.drug_a_ids + self.drug_b_ids:
            cid = _canonical_id(drug_id)
            if cid not in unique_ids:
                unique_ids[cid] = graph_store.num_nodes(drug_id)
        self.pair_node_counts = [(unique_ids[_canonical_id(a)], unique_ids[_canonical_id(b)]) for a, b in zip(self.drug_a_ids, self.drug_b_ids)]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.cell_indices is None or self.drug_a_indices is None or self.drug_b_indices is None:
            raise RuntimeError('cell/drug index map 尚未初始化。')
        return {'drug_a_id': self.drug_a_ids[idx], 'drug_b_id': self.drug_b_ids[idx], 'drug_a_index': self.drug_a_indices[idx], 'drug_b_index': self.drug_b_indices[idx], 'cell_index': self.cell_indices[idx], 'y': self.scores[idx], 'sensitivity_a': self.sensitivity_a[idx], 'sensitivity_b': self.sensitivity_b[idx]}

    @property
    def drug_ids(self) -> List[Any]:
        return self.drug_a_ids + self.drug_b_ids

class SizeAwareBatchSampler(Sampler[List[int]]):

    def __init__(self, pair_node_counts: Sequence[Tuple[int, int]], token_budget: int, max_batch_size: int, shuffle: bool, seed: int) -> None:
        self.pair_node_counts = list(pair_node_counts)
        self.token_budget = int(token_budget)
        self.max_batch_size = int(max_batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0
        self.start_batch = 0
        if self.token_budget <= 0 or self.max_batch_size <= 0:
            raise ValueError('token_budget 与 max_batch_size 必须 > 0。')
        self._sorted_indices = list(range(len(self.pair_node_counts)))
        self._sorted_indices.sort(key=lambda i: (max(self.pair_node_counts[i]), self.pair_node_counts[i][0] * self.pair_node_counts[i][1]))

    def _make_batches(self, epoch: int) -> List[List[int]]:
        n = len(self.pair_node_counts)
        indices = self._sorted_indices.copy()
        if self.shuffle:
            rng = random.Random(self.seed + epoch)
            window = max(self.max_batch_size * 16, 128)
            for start in range(0, n, window):
                sub = indices[start:start + window]
                rng.shuffle(sub)
                indices[start:start + window] = sub
        else:
            rng = None
        batches: List[List[int]] = []
        current: List[int] = []
        max_a = 0
        max_b = 0
        for idx in indices:
            na, nb = self.pair_node_counts[idx]
            next_max_a = max(max_a, na)
            next_max_b = max(max_b, nb)
            next_size = len(current) + 1
            next_cost = next_size * next_max_a * next_max_b
            if current and (next_size > self.max_batch_size or next_cost > self.token_budget):
                batches.append(current)
                current = []
                max_a = 0
                max_b = 0
                next_max_a = na
                next_max_b = nb
            current.append(idx)
            max_a = next_max_a
            max_b = next_max_b
        if current:
            batches.append(current)
        if self.shuffle and rng is not None:
            rng.shuffle(batches)
        return batches

    def set_epoch(self, epoch: int, start_batch: int=0) -> None:
        epoch = int(epoch)
        start_batch = int(start_batch)
        if epoch < 0:
            raise ValueError('sampler epoch 必须 >= 0。')
        batches = self._make_batches(epoch)
        if start_batch < 0 or start_batch > len(batches):
            raise ValueError(f'start_batch={start_batch} 超出当前 epoch 的 batch 数 {len(batches)}。')
        self.epoch = epoch
        self.start_batch = start_batch

    def __iter__(self):
        epoch = int(self.epoch)
        start_batch = int(getattr(self, 'start_batch', 0))
        batches = self._make_batches(epoch)
        self.epoch = epoch + 1
        self.start_batch = 0
        yield from batches[start_batch:]

    def __len__(self) -> int:
        batches = self._make_batches(int(self.epoch))
        start_batch = int(getattr(self, 'start_batch', 0))
        return max(0, len(batches) - start_batch)

class DeepDrugsCollator:

    def __init__(self, graph_store: DrugGraphStore) -> None:
        self.graph_store = graph_store

    @staticmethod
    def _dense_graph_batch(graphs: List[Data]) -> Dict[str, torch.Tensor]:
        if not graphs:
            raise ValueError('空分子图 batch。')
        batch_size = len(graphs)
        max_nodes = max((int(g.x.size(0)) for g in graphs))
        max_edges = max((int(g.edge_index.size(1)) for g in graphs))
        feat_dim = int(graphs[0].x.size(1))
        edge_dim = int(graphs[0].edge_attr.size(1))
        x = torch.zeros(batch_size, max_nodes, feat_dim, dtype=torch.float32)
        mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool)
        edge_index = torch.full((batch_size, 2, max_edges), -1, dtype=torch.long)
        edge_attr = torch.zeros(batch_size, max_edges, edge_dim, dtype=torch.float32)
        edge_mask = torch.zeros(batch_size, max_edges, dtype=torch.bool)
        for i, graph in enumerate(graphs):
            n = int(graph.x.size(0))
            e = int(graph.edge_index.size(1))
            if int(graph.x.size(1)) != feat_dim:
                raise ValueError('同一 batch 的分子图节点特征维度不一致。')
            if int(graph.edge_attr.size(1)) != edge_dim:
                raise ValueError('同一 batch 的分子图边特征维度不一致。')
            if int(graph.edge_attr.size(0)) != e:
                raise ValueError('edge_attr 行数与 edge_index 边数不一致。')
            x[i, :n] = graph.x
            mask[i, :n] = True
            if e > 0:
                edge_index[i, :, :e] = graph.edge_index
                edge_attr[i, :e] = graph.edge_attr
                edge_mask[i, :e] = True
        return {'x': x.contiguous(), 'mask': mask.contiguous(), 'edge_index': edge_index.contiguous(), 'edge_attr': edge_attr.contiguous(), 'edge_mask': edge_mask.contiguous()}

    def __call__(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        drug_a_graphs = [self.graph_store.get(x['drug_a_id']) for x in items]
        drug_b_graphs = [self.graph_store.get(x['drug_b_id']) for x in items]
        stack = lambda key: torch.stack([x[key] for x in items], dim=0)
        return {'drug_a': self._dense_graph_batch(drug_a_graphs), 'drug_b': self._dense_graph_batch(drug_b_graphs), 'drug_a_index': stack('drug_a_index'), 'drug_b_index': stack('drug_b_index'), 'cell_index': stack('cell_index'), 'y': stack('y'), 'sensitivity_a': stack('sensitivity_a'), 'sensitivity_b': stack('sensitivity_b')}

def build_dataloaders(train_csv: str, val_csv: str, test_csv: str, expression_path: str, mutation_path: str, cnv_path: str, graph_path: str, drug_id_path: str, smiles_feature_path: str, fingerprint_path: str, max_drug_nodes: Optional[int], pin_memory: bool, seed: int, reference_batch_size: int, max_train_batch_size: int, eval_budget_multiplier: float, max_eval_batch_size: int, num_workers: int=0) -> Tuple[DataLoader, DataLoader, DataLoader, DrugGraphStore, torch.Tensor, Dict[str, torch.Tensor], Dict[str, Any]]:
    cell_store = CellFeatureStore(expression_path=expression_path, mutation_path=mutation_path, cnv_path=cnv_path)
    graph_store = DrugGraphStore(graph_path=graph_path, drug_id_path=drug_id_path, max_nodes=max_drug_nodes)
    aux_store = DrugAuxFeatureStore(smiles_path=smiles_feature_path, fingerprint_path=fingerprint_path)
    train_ds = DrugCombDataset(train_csv)
    val_ds = DrugCombDataset(val_csv)
    test_ds = DrugCombDataset(test_csv)
    all_drug_ids = train_ds.drug_ids + val_ds.drug_ids + test_ds.drug_ids
    resolved_max_nodes = graph_store.resolve_max_nodes(train_ds.drug_ids)
    graph_store.infer_node_dim(train_ds.drug_ids)
    all_cell_ids = train_ds.cell_ids + val_ds.cell_ids + test_ds.cell_ids
    cell_bank, cell_index_map = cell_store.build_bank(all_cell_ids)
    aux_banks, drug_index_map = aux_store.build_bank(all_drug_ids)
    for ds in (train_ds, val_ds, test_ds):
        ds.set_cell_index_map(cell_index_map)
        ds.set_drug_index_map(drug_index_map)
        ds.set_pair_node_counts(graph_store)
    train_budget = int(reference_batch_size * resolved_max_nodes * resolved_max_nodes)
    eval_budget = max(train_budget, int(train_budget * float(eval_budget_multiplier)))
    train_sampler = SizeAwareBatchSampler(train_ds.pair_node_counts, token_budget=train_budget, max_batch_size=max_train_batch_size, shuffle=True, seed=seed)
    val_sampler = SizeAwareBatchSampler(val_ds.pair_node_counts, token_budget=eval_budget, max_batch_size=max_eval_batch_size, shuffle=False, seed=seed)
    test_sampler = SizeAwareBatchSampler(test_ds.pair_node_counts, token_budget=eval_budget, max_batch_size=max_eval_batch_size, shuffle=False, seed=seed)
    collate_fn = DeepDrugsCollator(graph_store)
    common = dict(num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, **common)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, **common)
    test_loader = DataLoader(test_ds, batch_sampler=test_sampler, **common)
    aux_meta: Dict[str, Any] = {'smiles_feature_dim': int(aux_store.smiles_feature_dim), 'fingerprint_dim': int(aux_store.fingerprint_dim)}
    return (train_loader, val_loader, test_loader, graph_store, cell_bank, aux_banks, aux_meta)
