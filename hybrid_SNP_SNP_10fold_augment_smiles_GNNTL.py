# -*- coding: utf-8 -*-
"""
手写自研图骨架网络 (AMGN) + 自适应高速公路门控融合 (HGF)
一站式脚本：
  - 阶段 1：SSNP 基础预测模型单次划分预训练（默认不运行）
  - 阶段 2：自适应跨相迁移十折交叉验证微调阶段（渐进式解冻 + 实时 Loss 监控版）
  - 特色 1：引入【渐进式解冻 (Gradual Unfreezing)】微调机制，保护预训练骨架特征
  - 特色 2：集成【SMILES 随机化数据增强】与【时间戳结果隔离存储】
"""

import os
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from datetime import datetime
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
try:
    from torch_scatter import scatter
except ImportError:
    from torch_geometric.utils import scatter

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Fragments
from rdkit.ML.Descriptors import MoleculeDescriptors
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, r2_score
from rdkit import RDLogger
import gc

# 环境配置
RDLogger.DisableLog('rdApp.*')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 0. 数据增强与渐进式解冻超参数配置
# ==========================================
AUGMENT_TRAIN = True      # 微调训练集中开启 SMILES 随机化增强
NUM_AUGMENTS = 5          # 增强倍数

# 渐进式解冻配置
FREEZE_EPOCHS = 15      # 前 N 个 Epoch 冻结 GNN 骨干，仅微调融合与头部层
STAGE2_INIT_LR = 0.0002   # 冻结阶段的学习率
STAGE2_FINE_TUNE_LR = 0.0001 # 解冻后的全局微调学习率

# ==========================================
# 1. 化学特征引擎
# ==========================================
base_desc_names = [d[0] for d in Descriptors._descList]
base_calc = MoleculeDescriptors.MolecularDescriptorCalculator(base_desc_names)
frag_funcs = [func_name for func_name in dir(Fragments) if func_name.startswith('fr_')]

def get_ultra_global_feat(mol):
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=2048)
    fp_arr = np.zeros((2048,), dtype=np.float32)
    Chem.DataStructs.ConvertToNumpyArray(fp, fp_arr)
    base_feats = list(base_calc.CalcDescriptors(mol))
    base_feats = np.nan_to_num(np.array(base_feats, dtype=np.float32), nan=0.0)
    base_feats = np.clip(base_feats, -1e6, 1e6)
    frag_feats = [float(getattr(Fragments, f_name)(mol)) for f_name in frag_funcs]
    return np.concatenate([fp_arr, base_feats, frag_feats])

def atom_to_feature(atom, mol):
    try:
        chg = float(atom.GetProp('_GasteigerCharge'))
        if np.isnan(chg) or np.isinf(chg): chg = 0.0
    except: chg = 0.0
    syms = ['As', 'B', 'Br', 'C', 'Cl', 'F', 'Fe', 'Ge', 'H', 'Hg', 'I', 'N', 'Ni', 'O', 'P', 'S', 'Se', 'Si', 'Sn', 'V', 'Zn']
    sym_feat = [float(atom.GetSymbol() == s) for s in syms]
    return sym_feat + [atom.GetAtomicNum() / 100.0, atom.GetDegree() / 6.0, atom.GetTotalNumHs() / 4.0, float(atom.GetIsAromatic()), float(atom.IsInRing()), chg]

def smiles_to_graph(smiles, y_raw, smiles_original=None):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: return None
        mol = Chem.AddHs(mol)
        AllChem.ComputeGasteigerCharges(mol)
        x = torch.tensor([atom_to_feature(a, mol) for a in mol.GetAtoms()], dtype=torch.float)
        edge_indices, edge_attrs = [], []
        for b in mol.GetBonds():
            f = [float(b.GetBondTypeAsDouble()), float(b.GetIsConjugated()), float(b.IsInRing())]
            edge_indices += [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()], [b.GetEndAtomIdx(), b.GetBeginAtomIdx()]]
            edge_attrs += [f, f]
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        g_feat = get_ultra_global_feat(mol)
        y = torch.tensor([y_raw], dtype=torch.float)
        
        orig_smi = smiles_original if smiles_original is not None else smiles
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, 
                    global_feat=torch.tensor(g_feat, dtype=torch.float).unsqueeze(0), 
                    smiles=smiles, smiles_original=orig_smi)
    except: return None

# ==========================================
# 1.5 SMILES 随机化数据增强
# ==========================================
def augment_smiles(smiles, num_augments=4):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [smiles]
    augmented = [smiles]
    max_attempts = num_augments * 10
    attempts = 0
    while len(augmented) < num_augments and attempts < max_attempts:
        attempts += 1
        try:
            random_smi = Chem.MolToSmiles(mol, doRandom=True, canonical=False)
            if random_smi and random_smi not in augmented:
                augmented.append(random_smi)
        except:
            pass
    return augmented

def process_df_to_graphs_with_opt_aug(df, ri_column, augment=False, num_augments=4):
    data_list = []
    for _, row in df.iterrows():
        orig_smi = row['SMILES']
        y_val = row[ri_column]
        if augment:
            aug_smis = augment_smiles(orig_smi, num_augments=num_augments)
            for smi in aug_smis:
                g = smiles_to_graph(smi, y_val, smiles_original=orig_smi)
                if g is not None:
                    data_list.append(g)
        else:
            g = smiles_to_graph(orig_smi, y_val, smiles_original=orig_smi)
            if g is not None:
                data_list.append(g)
    return data_list

# ==========================================
# 2. 缓存管理
# ==========================================
def get_cached_graphs_or_process(df, ri_column, cache_path):
    if os.path.exists(cache_path):
        print(f"📦 加载缓存: {cache_path}")
        try:
            return torch.load(cache_path, weights_only=False)
        except Exception as e:
            print(f"⚠️ 缓存加载失败: {e}")
    print(f"⏳ 特征提取中 (共 {len(df)} 结构)...")
    data_list = process_df_to_graphs_with_opt_aug(df, ri_column, augment=False)
    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(data_list, cache_path)
    except Exception as e:
        print(f"⚠️ 写入缓存失败: {e}")
    return data_list

# ==========================================
# 3. AMGN + HGF 模型定义
# ==========================================
class MolecularAttentionConv(MessagePassing):
    def __init__(self, in_channels, out_channels, edge_channels):
        super().__init__(aggr='add', node_dim=0)
        self.lin_src = nn.Linear(in_channels, out_channels)
        self.lin_dst = nn.Linear(in_channels, out_channels)
        self.lin_edge = nn.Linear(edge_channels, out_channels)
        self.att = nn.Parameter(torch.Tensor(1, out_channels))
        nn.init.xavier_uniform_(self.att)

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr, index, ptr, size_i):
        h_j = self.lin_src(x_j)
        h_i = self.lin_dst(x_i)
        h_e = self.lin_edge(edge_attr)
        alpha = torch.tanh(h_i + h_j + h_e)
        alpha = (alpha * self.att).sum(dim=-1)
        alpha = softmax(alpha, index, ptr, num_nodes=size_i)
        return alpha.unsqueeze(-1) * h_j

class CustomAttentiveGNNBackbone(nn.Module):
    def __init__(self, in_channels, hidden_channels, edge_channels, num_layers=4, num_timesteps=3, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.num_timesteps = num_timesteps
        self.node_init = nn.Sequential(nn.Linear(in_channels, hidden_channels), nn.SiLU())
        self.convs = nn.ModuleList()
        self.grus = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(MolecularAttentionConv(hidden_channels, hidden_channels, edge_channels))
            self.grus.append(nn.GRUCell(hidden_channels, hidden_channels))
        self.pool_gru = nn.GRUCell(hidden_channels, hidden_channels)
        self.pool_attn = nn.Sequential(nn.Linear(hidden_channels * 2, 1), nn.Sigmoid())
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, batch):
        h = self.dropout(self.node_init(x))
        for i in range(self.num_layers):
            msg = self.convs[i](h, edge_index, edge_attr)
            msg = self.dropout(msg)
            h = self.grus[i](msg, h)
        g_emb = scatter(h, batch, dim=0, reduce='sum')
        for _ in range(self.num_timesteps):
            g_broadcast = g_emb[batch]
            combined = torch.cat([h, g_broadcast], dim=-1)
            attn_weights = self.pool_attn(combined)
            attn_weights = softmax(attn_weights, batch, num_nodes=g_emb.size(0))
            aggregated_msg = scatter(h * attn_weights, batch, dim=0, reduce='sum')
            g_emb = self.pool_gru(aggregated_msg, g_emb)
        return g_emb

class HighwayGatedFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.tradeoff = nn.Parameter(torch.zeros(1))
        self.gate_g = nn.Linear(dim, dim)
        self.gate_f = nn.Linear(dim, dim)
        self.interact_proj = nn.Sequential(
            nn.Linear(dim * 2, dim * 2), nn.LayerNorm(dim * 2), nn.SiLU(), nn.Dropout(0.1)
        )

    def forward(self, g_emb, f_emb):
        raw_concat = torch.cat([g_emb, f_emb], dim=-1)
        g_gate = torch.sigmoid(self.gate_f(f_emb))
        f_gate = torch.sigmoid(self.gate_g(g_emb))
        g_gated = g_emb * g_gate
        f_gated = f_emb * f_gate
        gated_concat = torch.cat([g_gated, f_gated], dim=-1)
        gated_proj = self.interact_proj(gated_concat)
        return raw_concat + torch.tanh(self.tradeoff) * gated_proj

class UltimateHybridModel(nn.Module):
    def __init__(self, node_in, edge_in, global_in):
        super().__init__()
        self.global_in_dim = global_in  
        self.gnn = CustomAttentiveGNNBackbone(node_in, 320, edge_in, num_layers=4, num_timesteps=3, dropout=0.1)
        self.global_proj = nn.Sequential(
            nn.Linear(self.global_in_dim, 1024), nn.LayerNorm(1024), nn.SiLU(), nn.Dropout(0.2),
            nn.Linear(1024, 320), nn.SiLU()
        )
        self.fusion = HighwayGatedFusion(dim=320)
        self.head = nn.Sequential(nn.Linear(640, 512), nn.SiLU(), nn.Dropout(0.2), nn.Linear(512, 1))

    def forward(self, x, edge_index, edge_attr, batch, g_feat):
        if g_feat.shape[1] > self.global_in_dim:
            g_feat = g_feat[:, :self.global_in_dim]
        elif g_feat.shape[1] < self.global_in_dim:
            padding = torch.zeros(g_feat.shape[0], self.global_in_dim - g_feat.shape[1], dtype=g_feat.dtype, device=g_feat.device)
            g_feat = torch.cat([g_feat, padding], dim=1)

        g_emb = self.gnn(x, edge_index, edge_attr, batch)
        f_emb = self.global_proj(g_feat)
        combined = self.fusion(g_emb, f_emb)
        return self.head(combined), combined

# ==========================================
# 4. 训练与评估辅助函数
# ==========================================
def train_one_epoch(model, loader, optimizer, criterion, device, mean_val, std_val):
    model.train()
    total_loss = 0.0
    for d in loader:
        d = d.to(device)
        optimizer.zero_grad()
        pred, _ = model(d.x, d.edge_index, d.edge_attr, d.batch, d.global_feat)
        y_norm = (d.y.view(-1) - mean_val) / std_val
        loss = criterion(pred.view(-1), y_norm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * d.num_graphs
    return total_loss / len(loader.dataset)

def evaluate_mae(model, loader, device, mean_val, std_val):
    model.eval()
    all_preds, all_ys = [], []
    with torch.no_grad():
        for d in loader:
            d = d.to(device)
            pred, _ = model(d.x, d.edge_index, d.edge_attr, d.batch, d.global_feat)
            all_preds.append(pred.cpu().numpy() * std_val + mean_val)
            all_ys.append(d.y.cpu().numpy())
    return mean_absolute_error(np.concatenate(all_ys), np.concatenate(all_preds))

def get_gnn_predictions(loader, model, device, mean_val, std_val):
    model.eval()
    preds, ys, smiles_list = [], [], []
    with torch.no_grad():
        for d in loader:
            d = d.to(device)
            pred, _ = model(d.x, d.edge_index, d.edge_attr, d.batch, d.global_feat)
            preds.append(pred.cpu().numpy() * std_val + mean_val)
            ys.append(d.y.cpu().numpy())
            if hasattr(d, 'smiles_original'):
                smiles_list.extend(d.smiles_original)
            else:
                smiles_list.extend(d.smiles)
    return np.concatenate(preds).flatten(), np.concatenate(ys).flatten(), smiles_list

def save_predictions_to_csv(smiles_list, y_true, y_pred, save_path):
    df_res = pd.DataFrame({
        'SMILES': smiles_list,
        'True_RI': y_true,
        'Predicted_RI': y_pred,
        'Absolute_Error': np.abs(y_true - y_pred)
    })
    df_res.to_csv(save_path, index=False, encoding='utf-8-sig')

# ==========================================
# 5. 路径配置
# ==========================================
SMISTDNP_CSV = 'D:/2026/GC RI/20260626/data_new/process_ssnp/SSNP_merged_output.csv'
STDNP_CSV = 'D:/2026/GC RI/20260626/data_new/process_snp/SNP_merged_output.csv'
STDP_CSV = 'D:/2026/GC RI/20260626/data_new/process_sp/SP_merged_output.csv'

PRETRAIN_WEIGHT_DIR = 'D:/2026/GC RI/20260626/results/SSNP/seed2model_new/'
PRETRAIN_WEIGHT_PATH = os.path.join(PRETRAIN_WEIGHT_DIR, 'best_gnn_model.pt')

BASE_SNP_DIR = 'D:/2026/GC RI/20260626/results/SNP/'
BASE_SP_DIR = 'D:/2026/GC RI/20260626/results/SP/'

SSNP_CACHE_DIR = 'D:/2026/GC RI/20260626/results/SSNP/cache_seed2_2/'
SSNP_TRAIN_CACHE = os.path.join(SSNP_CACHE_DIR, 'ssnp_train_graphs.pt')
SSNP_VAL_CACHE = os.path.join(SSNP_CACHE_DIR, 'ssnp_val_graphs.pt')
SSNP_TEST_CACHE = os.path.join(SSNP_CACHE_DIR, 'ssnp_test_graphs.pt')

os.makedirs(PRETRAIN_WEIGHT_DIR, exist_ok=True)
os.makedirs(SSNP_CACHE_DIR, exist_ok=True)


# ==========================================
# 6. 阶段 1：SSNP 基础模型单次预训练
# ==========================================
def run_ssnp_pretraining():
    print("\n" + "="*50)
    print("🚀 启动阶段 1：SSNP 基础模型预训练")
    print("="*50)
    
    if not os.path.exists(SMISTDNP_CSV):
        raise FileNotFoundError(f"未找到 SSNP 预训练数据: {SMISTDNP_CSV}")
        
    df_ssnp = pd.read_csv(SMISTDNP_CSV).dropna().reset_index(drop=True)
    train_val_df, test_df = train_test_split(df_ssnp, test_size=0.10, random_state=2)
    train_df, val_df = train_test_split(train_val_df, test_size=0.111, random_state=2)
    
    train_graphs = get_cached_graphs_or_process(train_df, 'RI', SSNP_TRAIN_CACHE)
    val_graphs = get_cached_graphs_or_process(val_df, 'RI', SSNP_VAL_CACHE)
    test_graphs = get_cached_graphs_or_process(test_df, 'RI', SSNP_TEST_CACHE)
    
    train_ys = [g.y.item() for g in train_graphs]
    ssnp_mean, ssnp_std = np.mean(train_ys), np.std(train_ys)
    
    sample_g = train_graphs[0]
    NODE_IN = sample_g.x.shape[1]
    EDGE_IN = sample_g.edge_attr.shape[1]
    GLOBAL_IN = sample_g.global_feat.shape[1]
    
    train_loader = DataLoader(train_graphs, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=64, shuffle=False)
    
    model = UltimateHybridModel(NODE_IN, EDGE_IN, GLOBAL_IN).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.6, patience=10)
    criterion = nn.L1Loss()
    
    best_v_mae = float('inf')
    best_weights = None
    patience_counter = 0
    
    for epoch in range(1, 201):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, ssnp_mean, ssnp_std)
        v_mae = evaluate_mae(model, val_loader, device, ssnp_mean, ssnp_std)
        scheduler.step(v_mae)
        
        if v_mae < best_v_mae:
            best_v_mae = v_mae
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            
        if epoch % 20 == 0:
            print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | Val MAE: {v_mae:.2f}")
        if patience_counter >= 30:
            break
            
    torch.save({
        'model_state_dict': best_weights,
        'mean': ssnp_mean,
        'std': ssnp_std,
        'dims': (NODE_IN, EDGE_IN, GLOBAL_IN)
    }, PRETRAIN_WEIGHT_PATH)
    
    model.load_state_dict(best_weights)
    y_pred, y_true, smiles_list = get_gnn_predictions(test_loader, model, device, ssnp_mean, ssnp_std)
    SSNP_PRED_CSV_PATH = os.path.join(PRETRAIN_WEIGHT_DIR, 'ssnp_test_predictions.csv')
    save_predictions_to_csv(smiles_list, y_true, y_pred, SSNP_PRED_CSV_PATH)
    print("✅ 阶段 1 预训练完成。")


# ==========================================
# 7. 阶段 2：迁移学习十折交叉验证 (渐进式解冻版)
# ==========================================
def run_transfer_learning_cv(target_csv_path, phase_label, base_result_dir):
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(base_result_dir, f"run_{run_timestamp}")
    os.makedirs(save_dir, exist_ok=True)

    print("\n" + "="*60)
    print(f"🚀 启动阶段 2：自适应迁移微调 ({phase_label} 体系)")
    print(f"   📂 目标路径: {target_csv_path}")
    print(f"   📂 隔离输出目录: {save_dir}")
    print(f"   ⚙️ 增强配置: {AUGMENT_TRAIN} (x{NUM_AUGMENTS}) | 解冻周期设定: 前 {FREEZE_EPOCHS} Epochs 锁定骨干")
    print("="*60)
    
    if not os.path.exists(target_csv_path):
        raise FileNotFoundError(f"缺失目标色谱数据: {target_csv_path}")
        
    df_target = pd.read_csv(target_csv_path).dropna().reset_index(drop=True)
    
    temp_smi = df_target['SMILES'].iloc[0]
    sample_g = smiles_to_graph(temp_smi, 1000)
    NODE_IN = sample_g.x.shape[1]
    EDGE_IN = sample_g.edge_attr.shape[1]
    GLOBAL_IN = sample_g.global_feat.shape[1]
    
    GLOBAL_IN_FINAL = GLOBAL_IN
    state_dict_to_load = None
    
    # 动态分析并兼容任何特征维度修改
    if os.path.exists(PRETRAIN_WEIGHT_PATH):
        print(f"📖 读取 SSNP 预训练特征模型...")
        checkpoint = torch.load(PRETRAIN_WEIGHT_PATH, map_location=device, weights_only=False)
        state_dict_to_load = checkpoint.get('model_state_dict', checkpoint)
        
        if 'global_proj.0.weight' in state_dict_to_load:
            pretrained_global_in = state_dict_to_load['global_proj.0.weight'].shape[1]
            if pretrained_global_in != GLOBAL_IN:
                print(f"⚠️ 全局描述符输入发生变动 (预训练: {pretrained_global_in} -> 当前: {GLOBAL_IN})")
                print(f"   自适应处理：重置 global_proj（重新初始化），其余骨架权重保留迁移。")
                keys_to_delete = [k for k in state_dict_to_load.keys() if 'global_proj' in k]
                for k in keys_to_delete:
                    del state_dict_to_load[k]
                GLOBAL_IN_FINAL = GLOBAL_IN
            else:
                GLOBAL_IN_FINAL = pretrained_global_in
                print(f"🎯 维度完全一致，融合维度无缝对接: {GLOBAL_IN_FINAL}")

    kf = KFold(n_splits=10, shuffle=True, random_state=2)
    cv_maes = []
    
    all_cv_smiles = []
    all_cv_true = []
    all_cv_pred = []
    all_cv_folds = []
    
    for fold, (train_val_idx, test_idx) in enumerate(kf.split(df_target)):
        print(f"\n🌀 开启迁移微调第 {fold + 1} 折 / 共 10 折...")
        
        train_idx, val_idx = train_test_split(train_val_idx, test_size=0.111, random_state=2)
        
        df_train = df_target.iloc[train_idx].reset_index(drop=True)
        df_val = df_target.iloc[val_idx].reset_index(drop=True)
        df_test = df_target.iloc[test_idx].reset_index(drop=True)
        
        val_graphs = process_df_to_graphs_with_opt_aug(df_val, 'RI', augment=False)
        test_graphs = process_df_to_graphs_with_opt_aug(df_test, 'RI', augment=False)
        
        if AUGMENT_TRAIN:
            print(f"   🔥 训练集随机化扩增 (原始数: {len(df_train)} -> 增强数: {len(df_train) * NUM_AUGMENTS})...")
            train_graphs = process_df_to_graphs_with_opt_aug(df_train, 'RI', augment=True, num_augments=NUM_AUGMENTS)
        else:
            train_graphs = process_df_to_graphs_with_opt_aug(df_train, 'RI', augment=False)
            
        train_ys = [g.y.item() for g in train_graphs]
        t_mean, t_std = float(np.mean(train_ys)), float(np.std(train_ys))
        
        train_loader = DataLoader(train_graphs, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_graphs, batch_size=64, shuffle=False)
        test_loader = DataLoader(test_graphs, batch_size=64, shuffle=False)
        
        model = UltimateHybridModel(NODE_IN, EDGE_IN, GLOBAL_IN_FINAL).to(device)
        
        if state_dict_to_load is not None:
            model.load_state_dict(state_dict_to_load, strict=False)
            
        # 渐进式解冻策略配置
        is_unfrozen = True
        if state_dict_to_load is not None:
            for param in model.gnn.parameters():
                param.requires_grad = False
            is_unfrozen = False
            current_lr = STAGE2_INIT_LR
            print(f"     [渐进式解冻] 前 {FREEZE_EPOCHS} 个 Epoch 锁定 GNN 骨干。仅微调融合与头部结构...")
        else:
            current_lr = 0.0005
            
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=current_lr, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.6, patience=10)
        criterion = nn.L1Loss()
        
        best_v_mae = float('inf')
        best_weights = None
        patience_counter = 0
        
        for epoch in range(1, 301):
            if not is_unfrozen and epoch > FREEZE_EPOCHS:
                for param in model.gnn.parameters():
                    param.requires_grad = True
                
                # 重新构建优化器
                optimizer = torch.optim.AdamW(model.parameters(), lr=STAGE2_FINE_TUNE_LR, weight_decay=5e-4)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.6, patience=10)
                is_unfrozen = True
                print(f"     [渐进式解冻] Epoch {epoch}: GNN 骨干已解锁，开启全局微调 (学习率调整为 {STAGE2_FINE_TUNE_LR})...")
            
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, t_mean, t_std)
            v_mae = evaluate_mae(model, val_loader, device, t_mean, t_std)
            scheduler.step(v_mae)
            
            # --- 实时输出损失变化曲线数据 ---
            if epoch == 1 or epoch % 10 == 0:
                print(f"       Epoch {epoch:3d} | Train Loss (Norm L1): {train_loss:.4f} | Val MAE (Raw): {v_mae:.2f}")
            
            if v_mae < best_v_mae:
                best_v_mae = v_mae
                best_weights = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= 35:
                print(f"     [早停触发] 第 {epoch} 周期提前结束训练 | 本折最佳 Val MAE: {best_v_mae:.2f}")
                break
                
        fold_model_path = os.path.join(save_dir, f'{phase_label.lower()}_model_fold_{fold + 1}.pth')
        torch.save({
            'model_state_dict': best_weights,
            'mean': t_mean,
            'std': t_std,
            'dims': (NODE_IN, EDGE_IN, GLOBAL_IN_FINAL)
        }, fold_model_path)
        
        model.load_state_dict(best_weights)
        y_pred, y_true, smiles_list = get_gnn_predictions(test_loader, model, device, t_mean, t_std)
        fold_mae = mean_absolute_error(y_true, y_pred)
        fold_r2 = r2_score(y_true, y_pred)
        
        print(f"✨ Fold {fold + 1} 微调测试表现 - MAE: {fold_mae:.2f} | R²: {fold_r2:.4f}")
        cv_maes.append(fold_mae)
        
        fold_csv_path = os.path.join(save_dir, f'{phase_label.lower()}_fold_{fold + 1}_test_predictions.csv')
        save_predictions_to_csv(smiles_list, y_true, y_pred, fold_csv_path)
        
        all_cv_smiles.extend(smiles_list)
        all_cv_true.extend(y_true)
        all_cv_pred.extend(y_pred)
        all_cv_folds.extend([fold + 1] * len(smiles_list))
        
    df_all_cv = pd.DataFrame({
        'SMILES': all_cv_smiles,
        'True_RI': all_cv_true,
        'Predicted_RI': all_cv_pred,
        'Fold_Index': all_cv_folds,
        'Absolute_Error': np.abs(np.array(all_cv_true) - np.array(all_cv_pred))
    })
    total_pred_csv_path = os.path.join(save_dir, f'{phase_label.lower()}_test_predictions.csv')
    df_all_cv.to_csv(total_pred_csv_path, index=False, encoding='utf-8-sig')
    print(f"\n📂 已合并保存 {phase_label} 色谱系统交叉验证预测数据至: {total_pred_csv_path}")
    print(f"🎯 {phase_label} 迁移微调十折最终表现均值: MAE: {np.mean(cv_maes):.2f} ± {np.std(cv_maes):.2f}")


# ==========================================
# 8. 执行入口
# ==========================================
if __name__ == '__main__':
    # 是否需要训练第一阶段模型
    RUN_PRETRAIN = False 
    
    if RUN_PRETRAIN:
        run_ssnp_pretraining()
        gc.collect()
        torch.cuda.empty_cache()
      # 微调 SP 体系
    run_transfer_learning_cv(
          target_csv_path=STDP_CSV,
          phase_label="SP",
          base_result_dir=BASE_SP_DIR
      )
      
    
    # 微调 SNP 体系
    run_transfer_learning_cv(
        target_csv_path=STDNP_CSV,
        phase_label="SNP",
        base_result_dir=BASE_SNP_DIR
    )
    
    gc.collect()
    torch.cuda.empty_cache()
    
    
  