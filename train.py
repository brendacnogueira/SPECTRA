#!/usr/bin/env python
"""
Spectral Learning for Molecular Property Prediction (PyTorch Geometric)

This single-file script trains a spectral GNN on a MoleculeNet dataset (default: ESOL)
using Chebyshev graph convolutions (ChebConv) or classic GCN (GCNConv).

Key features
------------
- Loads molecular graphs from PyG's MoleculeNet datasets (ESOL, FreeSolv, Lipophilicity, etc.).
- Optional Laplacian positional encodings (LapPE): top-k eigenvectors added to node features.
- Choice of spectral layers: ChebConv (K-order) or GCNConv.
- Edge attributes (bond types) projected to scalar weights and passed to ChebConv.
- Regression head with MAE/RMSE metrics and CSV dump of predictions.
- Reproducible splits, gradient clipping, cosine LR schedule, early stopping.
"""
from __future__ import annotations
import argparse
import os
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import ChebConv, GCNConv, GINConv, global_mean_pool
from torch_geometric.data import Data

# Datasets
from torch_geometric.datasets import MoleculeNet
import numpy as np
from ogb.utils.features import (atom_to_feature_vector,bond_to_feature_vector,atom_feature_vector_to_dict,bond_feature_vector_to_dict,allowable_features) 
import itertools
import pandas as pd
from typing import List, Tuple
# -----------------------------
# Utilities
# -----------------------------
import torch

import numpy as np

from utils import smiles2graph,augment_data
from sklearn.model_selection import KFold, train_test_split
import math
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KernelDensity

param_grid = {
        "hidden": [128, 256, 512],
        "layers": [3, 4, 5],
        "dropout": [0.0, 0.1, 0.3],
        "lr": [1e-3, 2e-3, 5e-4],
        "model": ["cheb"],
        "k": [2, 3, 5],
        'epochs':[500],
        'batch_size':[32,64], #128 for lipo e esol?
    }
keys, values = zip(*param_grid.items())
all_combinations = list(itertools.product(*values))
    
def seed_everything(seed: int = 42):
    import random, os
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # For reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"  # for CUDA >= 10.2
    
    # PyTorch 1.8+ has this to enforce deterministic behavior
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass




def train_val_test_split(dataset, seed=42, ratios=(0.8, 0.1, 0.1)):
    from torch.utils.data import random_split
    n = len(dataset)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    n_test = n - n_train - n_val
    gen = torch.Generator().manual_seed(seed)
    return random_split(dataset, [n_train, n_val, n_test], generator=gen)





class SpectralBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, kind: str = "cheb", k: int = 3, dropout: float = 0.0):
        super().__init__()
        self.kind = kind
        if kind == "cheb":
            self.conv = ChebConv(in_dim, out_dim, K=k, normalization='sym')
        elif kind == "gcn":
            self.conv = GCNConv(in_dim, out_dim, improved=False, cached=False, add_self_loops=True, normalize=True)
        
        else:
            raise ValueError("kind must be 'cheb' or 'gcn'")
        self.edge_proj = nn.Linear(3, 1) if kind == "cheb" else None
        self.norm = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr=None):
        
        if self.kind == "cheb" and edge_attr is not None:
            edge_attr = edge_attr.float()  # ensure dtype compatibility
            edge_weight = torch.relu(self.edge_proj(edge_attr).squeeze(-1)) + 1e-6

           
        if self.kind == "cheb":
            x = x.float()  # ensure dtype compatibility
            x = self.conv(x, edge_index, edge_weight)
            
        else:
            x = self.conv(x, edge_index)
        x = self.norm(x)
        x = F.silu(x)
        x = self.dropout(x)
        
        return x


class SpectralGNN(nn.Module):
    def __init__(self, in_dim: int, hidden: int, layers: int, out_dim: int, kind: str = 'cheb', k: int = 3, dropout: float = 0.1):
        super().__init__()
        dims = [in_dim] + [hidden] * layers
        self.blocks = nn.ModuleList([
            SpectralBlock(dims[i], dims[i+1], kind=kind, k=k, dropout=dropout)
            for i in range(len(dims)-1)
        ])
        self.readout = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim)
        )

    def forward(self, data: Data):
        
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = getattr(data, 'edge_attr', None)
        
        for blk in self.blocks:
            x = blk(x, edge_index, edge_attr)
            
        g = global_mean_pool(x, batch)
       
        return self.readout(g), g 


@dataclass
class Config:
    dataset: str = "ESOL"
    target: int = 0
    model: str = "gcn"
    k: int = 3
    lap_pe_dim: int = 3
    hidden: int = 256
    layers: int = 4
    dropout: float = 0.1
    batch_size: int = 64
    epochs: int = 500
    lr: float = 2e-3
    weight_decay: float = 1e-5
    seed: int = 42
    out_csv: Optional[str] = None
    patience: int = 30


class StandardScaler:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, y: torch.Tensor):
        self.mean = y.mean()
        self.std = y.std().clamp_min(1e-8)

    def transform(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.mean) / self.std

    def inverse_transform(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.std + self.mean









@dataclass
class Config:
    dataset: str = "ESOL"
    target: int = 0  # Some datasets have multiple targets
    model: str = "cheb"  # 'cheb' or 'gcn'
    k: int = 3
    lap_pe_dim: int = 8
    hidden: int = 256
    layers: int = 4
    dropout: float = 0.1
    batch_size: int = 64
    epochs: int = 200
    lr: float = 2e-3
    weight_decay: float = 1e-5
    seed: int = 42
    out_csv: Optional[str] = True
    patience: int = 30

class StandardScaler:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, y: torch.Tensor):
        self.mean = y.mean()
        self.std = y.std().clamp_min(1e-8)

    def transform(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.mean) / self.std

    def inverse_transform(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.std + self.mean




def load_dataset(name: str, target: int) -> Tuple[torch.utils.data.Dataset, int]:
    root = os.path.join(os.getcwd(), 'data', name)
    dataset = MoleculeNet(root=root, name=name)
   
    # Ensure x exists (some datasets use None); use atom features in dataset if present
    if dataset.num_node_features == 0:
        raise RuntimeError(f"Dataset {name} has no node features prepared. Ensure RDKit is installed.")
    # Reduce to a single target dimension if needed
    if dataset.y.dim() == 2 and dataset.y.size(1) > 1:
        y = dataset.y[:, target:target+1]
        dataset.data.y = y
        dataset.slices['y'] = dataset.slices['y']  # unchanged structure
    return dataset, dataset.num_node_features

def load_dataset_from_csv(csv_file: str, target_col: str) -> Tuple[List[Data], int]:
    df = pd.read_csv(csv_file)
    data_list = []
    for _, row in df.iterrows():
        data = smiles2graph(row['smiles'], row[target_col])
        data_list.append(data)
 
    # Infer number of node features from first molecule
    num_node_features = data_list[0].x.shape[1] if len(data_list) > 0 else 0
    return data_list, num_node_features



def make_model(in_dim: int, cfg: Config, out_dim: int = 1) -> nn.Module:
    return SpectralGNN(in_dim=in_dim , hidden=cfg.hidden, layers=cfg.layers,
                       out_dim=out_dim, kind=cfg.model, k=cfg.k, dropout=cfg.dropout)

import torch
import torch.nn.functional as F

import torch

def full_pairwise_loss(z, d_target, eps=1e-8):
    """
    z: (B, D) embeddings
    d_target: (B, B) matrix of target distances (symmetric, zero diagonal)
    """
    B = z.size(0)
    
    # Pairwise euclidean distances in embedding space
    diff = z.unsqueeze(1) - z.unsqueeze(0)       # (B, B, D)
    delta = torch.norm(diff, dim=-1)             # (B, B)

    # Mask upper triangle (i < j) to avoid duplicate pairs and diagonal
    mask = torch.triu(torch.ones(B, B, device=z.device), diagonal=1).bool()
    delta_vec = delta[mask]                      # (P,)
    d_target_vec = d_target[mask]                # (P,)

    # Optimal scaling alpha*
    num = torch.sum(delta_vec * d_target_vec)
    den = torch.sum(d_target_vec ** 2) + eps
    alpha = num / den

    # Loss
    loss = torch.mean((delta_vec - alpha * d_target_vec) ** 2)
  
    return loss, alpha.detach()


def train_one_epoch(model, loader, opt, scaler_y: StandardScaler, device, lw_xenvs:float=0.1,clip: float = 1.0):
    model.train()
    total = 0.0
    for data in loader:
        data = data.to(device)
        opt.zero_grad(set_to_none=True)
        pred, rep = model(data)

        #distance_matrix = torch.abs(data.y.view(-1, 1) - data.y.view(-1, 1).T)
        #rep_loss,_=full_pairwise_loss(rep,distance_matrix)
        y = scaler_y.transform(data.y.view(-1, 1).to(device))
        loss= F.l1_loss(pred, y)
       
        #loss+=rep_loss*lw_xenvs
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        total += loss.item() * data.num_graphs
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, scaler_y: StandardScaler, device, bandwidth: float = 0.5):
    model.eval()
    mae_total, mse_total, n_total = [], [], 0
    weighted_mae_total, weight_sum = 0.0, 0.0

    # ---- First: collect all targets to estimate density ----
    all_targets = []
    for data in loader:
        all_targets += data.y.view(-1).tolist()
    all_targets = np.array(all_targets).reshape(-1, 1)

    # KDE fit
    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(all_targets)
    log_density = kde.score_samples(all_targets)
    density = np.exp(log_density)
    weights_all = 1.0 / density
    weights_all = weights_all / weights_all.sum()   # normalize

    # ---- Second: iterate and compute metrics ----
    idx = 0  # to index weights_all
    for data in loader:
        data = data.to(device)
        pred,_ = model(data)
        y_true = data.y.view(-1, 1).to(device)
        y_hat = scaler_y.inverse_transform(pred)

        diff = (y_hat - y_true).abs()
        mae = diff.reshape(-1).tolist()
        mse = ((y_hat - y_true) ** 2).reshape(-1).tolist()

        # assign weights for this batch
        n = y_true.shape[0]
        batch_weights = torch.tensor(weights_all[idx:idx+n], device=device, dtype=torch.float32)
        weighted_mae_total += (diff.view(-1) * batch_weights).sum().item()
        weight_sum += batch_weights.sum().item()
        idx += n

        mae_total += mae
        mse_total += mse
        n_total += data.num_graphs

    mae = sum(mae_total) / n_total
    mse = sum(mse_total) / n_total
    rmse = math.sqrt(mse)
    weighted_mae = weighted_mae_total / weight_sum if weight_sum > 0 else 0.0

    return mae, mse, rmse, weighted_mae


@torch.no_grad()
def dump_predictions(model, loader, scaler_y: StandardScaler, device):
    import pandas as pd
    model.eval()
    rows = []
    for data in loader:
        data = data.to(device)
        pred,_ = model(data)
        y_true = data.y.view(-1, 1).to(device)
        y_hat = scaler_y.inverse_transform(pred)
        for t, p in zip(y_true.view(-1).tolist(), y_hat.view(-1).tolist()):
            rows.append({"true": t, "predicted": p})
    df = pd.DataFrame(rows)
    
    return df

dict_target={'melting':["melting"],"esol":["measured log solubility in mols per litre"],'lipo':['y'],'freesolv':['expt'],
             'QM9':['homo','lumo','gap','r2','zpve','cv','mu','alpha'],
             'freesolv_augmented':['y'],}
dict_perc={'freesolv':0.25,'esol':0.10,'lipo':0.10}

def train_model(in_dim,train_set,val_set,cfg,device,perc):
    
    # Pre-compute LapPE per-batch inside collate to avoid storing large tensors in dataset
    #def _collate(batch):
    #    return collate_with_lappe(batch, cfg.lap_pe_dim)
    train_set,aug_data=augment_data(train_set,perc)
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True)
    #train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=False)
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False)

    # Standardize targets using train split
    scaler_y = StandardScaler()
    ys = []
    for d in train_set:
        ys.append(d.y.view(-1))
    y_train_all = torch.cat(ys, dim=0).float()
    scaler_y.fit(y_train_all)

    model = make_model(in_dim=in_dim, cfg=cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    best_val = float('inf')
    best_rmse = float('inf')
    best_state = None
    patience = cfg.patience
    bad = 0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, opt, scaler_y, device)
        val_mae, val_mse, val_rmse, weighted_mae = evaluate(model, val_loader, scaler_y, device)
        sched.step()
        dt = time.time() - t0
        print(f"Epoch {epoch:03d} | loss {train_loss:.4f} | val MAE {val_mae:.4f} RMSE {val_rmse:.4f}   WMAE {weighted_mae:.4f} | {dt:.1f}s")
        # Early stopping on MAE
        if val_mae < best_val - 1e-5:
            best_val = val_mae
            best_rmse = val_rmse
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            bad = 0
        
        else:
            bad += 1
            if bad >= patience:
                print("Early stopping.")
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, (best_val,best_rmse),scaler_y,aug_data


def hyperparameter_search(dataset,dataset_name,in_dim,target,device):
    best_config, best_score = None, float("inf")
    results_log = []
    print(f"Total configs to test: {len(all_combinations)}")
    i=1
    for combo in all_combinations:
        params = dict(zip(keys, combo))
        print(f"{i}/{len(all_combinations)}")
        print(params)
        cfg = Config(**params)
        seed_everything(cfg.seed)
        i+=1
        results_hyper=[]
        
        kf=KFold(n_splits=5,shuffle=True, random_state=42)
        for split, (train_index, test_index) in enumerate(kf.split(dataset)):
            #train_set, val_set, test_set = train_val_test_split(dataset, seed=cfg.seed)
            train_index, val_index=train_test_split(train_index, test_size=0.25, shuffle=True, random_state=42)
            train_set=[dataset[i] for i in train_index]
            val_set=[dataset[i] for i in val_index]
            _,(best_val,best_rmse),scaler_y=train_model(in_dim,train_set,val_set,cfg,device)
            results_hyper.append((best_val,best_rmse))

        mean_mae = np.mean([r[0] for r in results_hyper])
        mean_rmse = np.mean([r[1] for r in results_hyper])
        results_log.append({"target": target, **params, "MAE": mean_mae, "RMSE": mean_rmse})

        if mean_mae < best_score:
            best_score, best_config = mean_mae, {**params, "target": target}
        print(best_score)
        
    pd.DataFrame(results_log).to_csv(f"results/{dataset_name}_hyper_search.csv", index=False)
    print(f"\nBest config: {best_config} with MAE={best_score:.4f}")
    return best_config
    

def main():
    parser = argparse.ArgumentParser(description="Spectral learning for molecular property prediction")
    parser.add_argument('--dataset', type=str, default='ESOL', help='MoleculeNet dataset name (e.g., ESOL, FreeSolv, Lipophilicity)')
    parser.add_argument('--target', type=int, default=0, help='Target column index if multi-target')
    parser.add_argument('--model', type=str, default='cheb', choices=['cheb', 'gcn'])
    parser.add_argument('--k', type=int, default=2, help='Chebyshev polynomial order (for cheb)')
    #parser.add_argument('--lap-pe-dim', type=int, default=3, help='Number of Laplacian eigenvectors to append')
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--layers', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=str, default=None, help='Path to save predictions CSV on the test set')
    args = parser.parse_args()
    
    
    
    for dataset_name in ['freesolv', 'esol', 'lipo']:
        results=pd.DataFrame()
        results_time={'dataset':[],'split':[],'time':[]}
        aug_dataset=pd.DataFrame()
        for target in dict_target[dataset_name]:
            perc=dict_perc[dataset_name]
            dataset, in_dim = load_dataset_from_csv(f"datasets/{dataset_name}/{dataset_name}.csv", target_col=target)
        
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            print(f"Device: {device}")
            
            #best_config=hyperparameter_search(dataset,dataset_name,in_dim,target,device)
            #cfg = Config(**best_config)
            cfg = Config(dataset=args.dataset, target=args.target, model=args.model, k=args.k,
                        hidden=args.hidden, layers=args.layers,
                        dropout=args.dropout, batch_size=args.batch_size, epochs=args.epochs,
                        lr=args.lr, weight_decay=args.weight_decay, seed=args.seed,
                        out_csv=args.out)

            seed_everything(cfg.seed)
    
            # Create splits
            
            kf=KFold(n_splits=5,shuffle=True, random_state=42)
            for split, (train_index, test_index) in enumerate(kf.split(dataset)):
                #train_set, val_set, test_set = train_val_test_split(dataset, seed=cfg.seed)

                train_index, val_index=train_test_split(train_index, test_size=0.25, shuffle=True, random_state=42)
                train_set=[dataset[i] for i in train_index]
                val_set=[dataset[i] for i in val_index]
                start=time.perf_counter()
                model,_,scaler_y,aug_data=train_model(in_dim,train_set,val_set,cfg,device,perc)
                end=time.perf_counter()
                train_time=end-start

                test_set=[dataset[i] for i in test_index]
                test_loader = DataLoader(test_set, batch_size=cfg.batch_size, shuffle=False)

                # Pre-compute LapPE per-batch inside collate to avoid storing large tensors in dataset
                #def _collate(batch):
                #    return collate_with_lappe(batch, cfg.lap_pe_dim)


                test_mae,test_mse, test_rmse, test_wmae = evaluate(model, test_loader, scaler_y, device)
                print(f"Test: MAE {test_mae:.4f} | RMSE {test_rmse:.4f} | WMAE {test_wmae:.4f}")

                out=dump_predictions(model, test_loader, scaler_y, device)
                out['split']=split
                out['target']=target
                results=pd.concat([results,out])
                
                aug_data=pd.DataFrame(aug_data)
                aug_data.rename(columns={'y':target},inplace=True)
                aug_dataset=pd.concat([aug_dataset,aug_data])

                results_time['dataset'].append(dataset_name)
                results_time['split'].append(split)
                results_time['time'].append(train_time)
                print(results_time)

        
        path = f'ablation/none_none_{dataset_name}.csv'
        results['dataset']=dataset_name
        #aug_dataset.to_csv(f'results/aug_{dataset_name}.csv',index=False)
        results.to_csv(path, index=False)
        #pd.DataFrame(results_time).to_csv(f'results/time_{dataset_name}.csv', index=False)
        print(f"Saved predictions to {path}") 





if __name__ == '__main__':
    main()
