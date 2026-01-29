import os
import pandas as pd

from ogb.utils.features import (atom_to_feature_vector,bond_to_feature_vector,atom_feature_vector_to_dict,bond_feature_vector_to_dict,allowable_features) 
from rdkit.Chem import AllChem
from rdkit import Chem
import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore", category=UserWarning) # Ignores UserWarnings
from torch_geometric.data import Data
from sklearn.neighbors import KernelDensity
import numpy as np
from scipy.linalg import svd, qr, eigh
from scipy.optimize import linear_sum_assignment
import ot
import numpy as np

def get_sorted_graphs_by_distance(idx, distance_matrix, graphs):
    """
    Retrieve the indices of graphs sorted by distance from the graph at index `idx`,
    from closest to farthest.
    """
    # Copy row to avoid modifying the original distance matrix
    distances = distance_matrix[idx].copy()
    
    # Set self-distance to infinity so it won't be included as closest
    distances[idx] = np.inf  
    
    # Get indices that would sort the distances (from closest to farthest)
    sorted_indices = np.argsort(distances)
    
    # Return sorted indices and the corresponding graphs
    sorted_graphs = [graphs[i] for i in sorted_indices]
    
    return sorted_indices, sorted_graphs
def smiles2graph(smiles_string, y):
    """
    Converts SMILES string to PyG Data object
    """
    mol = Chem.MolFromSmiles(smiles_string)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles_string}")

    # --- Node features ---
    atom_features_list = []
    atom_num = []
    for atom in mol.GetAtoms():
        atom_features_list.append(atom_to_feature_vector(atom))  # user-defined
        atom_num.append(atom.GetAtomicNum())

    x = torch.tensor(atom_features_list, dtype=torch.float)
    num_nodes = len(atom_features_list)

    # --- Edge features ---
    num_bond_features = 3  # bond type, bond stereo, is_conjugated
    
    edges_list = []
    edge_features_list = []

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edge_feature = bond_to_feature_vector(bond)  # user-defined

        # Add edges in both directions
        edges_list += [[i, j], [j, i]]
        edge_features_list += [edge_feature, edge_feature]

    if len(edges_list) > 0:
        edge_index = torch.tensor(edges_list, dtype=torch.long).t().contiguous()  # shape [2, num_edges]
        edge_attr = torch.tensor(edge_features_list, dtype=torch.float)           # shape [num_edges, num_features]
    else:
        edge_index = torch.empty((2,0), dtype=torch.long)
        edge_attr = torch.empty((0, num_bond_features), dtype=torch.float)  # <- important

    # --- Target ---
    y_tensor = torch.tensor([y], dtype=torch.float) if y is not None else None

    # --- PyG Data ---
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y_tensor, atomic_num=atom.GetAtomicNum())


from rdkit import Chem

def graph2smiles(graph):
    """
    Converts graph dictionary back to a SMILES string
    using the provided atom and bond feature mappings.
    """
    mol = Chem.RWMol()
    idx_map = {}
   
    # --- Add atoms ---
    for i, atom_feat in enumerate(graph['node_feat']):
        atom_dict = atom_feature_vector_to_dict(atom_feat)
       
        # Atomic number
        atomic_num = atom_dict['atomic_num']
        if atomic_num == 'misc':  # fallback for unknown
            atomic_num = 6  # default to Carbon

        atom = Chem.Atom(int(atomic_num))

        # Formal charge
        if atom_dict['formal_charge'] != 'misc':
            atom.SetFormalCharge(int(atom_dict['formal_charge']))

        # Chirality
        if atom_dict['chirality'] != 'misc':
            try:
                atom.SetChiralTag(getattr(Chem.rdchem.ChiralType, atom_dict['chirality']))
            except:
                pass

        # Hybridization
        if atom_dict['hybridization'] != 'misc':
            try:
                atom.SetHybridization(getattr(Chem.rdchem.HybridizationType, atom_dict['hybridization']))
            except:
                pass

        # Aromaticity
        atom.SetIsAromatic(bool(atom_dict['is_aromatic']))
        

        idx = mol.AddAtom(atom)
        idx_map[i] = idx

    # --- Add bonds ---
    edge_index = graph['edge_index']
    edge_feat = graph['edge_feat']
    added_bonds = set()

    for k in range(edge_index.shape[1]):
        i, j = edge_index[:, k]
        if (i, j) in added_bonds or (j, i) in added_bonds:
            continue

        bond_dict = bond_feature_vector_to_dict(edge_feat[k])

        # Bond type
        bond_type = Chem.rdchem.BondType.SINGLE
        if bond_dict['bond_type'] == 'DOUBLE':
            bond_type = Chem.rdchem.BondType.DOUBLE
        elif bond_dict['bond_type'] == 'TRIPLE':
            bond_type = Chem.rdchem.BondType.TRIPLE
        elif bond_dict['bond_type'] == 'AROMATIC':
            bond_type = Chem.rdchem.BondType.AROMATIC
       
        mol.AddBond(idx_map[int(i)], idx_map[int(j)], bond_type)

        # Stereo
        bond = mol.GetBondBetweenAtoms(idx_map[int(i)], idx_map[int(j)])
        if bond_dict['bond_stereo'] != 'STEREONONE':
            try:
                bond.SetStereo(getattr(Chem.rdchem.BondStereo, bond_dict['bond_stereo']))
            except:
                pass

        # Conjugation
        bond.SetIsConjugated(bool(bond_dict['is_conjugated']))

        added_bonds.add((i, j))
        added_bonds.add((j, i))

    # --- Finalize and return SMILES ---
    mol = mol.GetMol()
    mol.UpdatePropertyCache(strict=False)
    try:
        Chem.SanitizeMol(mol)
    except Chem.AtomValenceException:
        #print("Warning: valence violation, trying relaxed sanitize")
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_ADJUSTHS)

    smiles = Chem.MolToSmiles(mol, canonical=True)
    return smiles

import numpy as np

def laplacians_per_edge_attr(edge_index, edge_attr, num_nodes):
    """
    Compute one unnormalized Laplacian per edge attribute.
    Handles undirected edges correctly and preserves all unique edges.
    """
    edge_index = edge_index.numpy() if isinstance(edge_index, np.ndarray) is False else edge_index
    edge_attr = edge_attr.numpy() if isinstance(edge_attr, np.ndarray) is False else edge_attr

    num_features = edge_attr.shape[1]
    laplacians = []
    A=[]
    for f in range(num_features):
        W = np.zeros((num_nodes, num_nodes))
        seen_edges = set()

        for (u, v), attr in zip(zip(edge_index[0], edge_index[1]), edge_attr):
            a, b = min(u, v), max(u, v)  # canonical ordering
            if (a, b) in seen_edges:
                continue
            seen_edges.add((a, b))
            W[a, b] = attr[f]
            W[b, a] = attr[f]

        D = np.diag(W.sum(axis=1))
        L = D - W
        laplacians.append(L)
        A.append(W)

    return laplacians, A


def reconstruct_graph_from_laplacians(laplacians, tol=1e-8):
    """
    Reconstructs edge_index and edge_attr from a list of Laplacians.
    Produces both directions for undirected edges and preserves all features.
    """
    num_nodes = laplacians[0].shape[0]
    num_features = len(laplacians)

    # Recover adjacency matrices per feature
    adj_matrices = []
    for L in laplacians:
        
        W = -L.copy()
        np.fill_diagonal(W, 0)       # remove degree info
        W = np.clip(W, 0, None)
        W[W < tol] = 0               # remove tiny negatives

        adj_matrices.append(W)

    adj_matrices = np.stack(adj_matrices, axis=-1)  # [num_nodes, num_nodes, num_features]

    edges_list = []
    edge_features_list = []

    for u in range(num_nodes):
        for v in range(u + 1, num_nodes):
            feat = adj_matrices[u, v, :]
            if np.any(feat > 0):
                edges_list.append((u, v))
                edges_list.append((v, u))  # both directions
                edge_features_list.append(feat)
                edge_features_list.append(feat)

    edge_index = np.array(edges_list, dtype=np.int64).T
    edge_attr = np.array(edge_features_list, dtype=np.int64)

    return edge_index, edge_attr

def get_adjacences(graphs):
    graph_laplacians=[]
    graph_adjacences=[]
    for graph in graphs:
        num_nodes = graph['node_feat'].shape[0]
        edge_attr=graph['edge_feat']+1

        laplacians,adjacences = laplacians_per_edge_attr(graph['edge_index'], edge_attr, num_nodes)
        graph_laplacians.append(laplacians)
        graph_adjacences.append(adjacences)
        #print(f"Number of normalized Laplacians: {len(laplacians)}, shape of one Laplacian: {laplacians[0].shape}")
        #edge_index, edge_attr = reconstruct_graph_from_laplacians(laplacians)
        #edge_attr-=1

    #print(edge_index, edge_attr)
    return graph_laplacians,graph_adjacences


# ---------------------------
# Utils
# ---------------------------



def to_laplacian(A):
    D = np.diag(A.sum(axis=1))
    return D - A

def permute_matrix(M, pi):
    """Reordena linhas/colunas de M de acordo com pi (índices alvo)."""
    return M[pi, :][:, pi]

def permute_features(X, pi):
    """Reordena linhas (nós) de X de acordo com pi."""
    return X[pi, :]

# ---------------------------
# 1) Padroniza grafos
# ---------------------------
def pad_graphs(A, B, X_A=None, X_B=None):
    nA, nB = A.shape[0], B.shape[0]
    n = max(nA, nB)

    A_pad = np.zeros((n, n), dtype=float)
    B_pad = np.zeros((n, n), dtype=float)
    A_pad[:nA, :nA] = A
    B_pad[:nB, :nB] = B

    X_A_pad = None if X_A is None else np.zeros((n, X_A.shape[1]), dtype=float) 
    X_B_pad = None if X_B is None else np.zeros((n, X_B.shape[1]), dtype=float) 
    if X_A is not None: 
        X_A_pad[:nA, :] = X_A 
    if X_B is not None: 
        
        X_B_pad[:nB, :] = X_B

    return A_pad, B_pad, X_A_pad, X_B_pad

# ---------------------------
# 2) Matching via (Fused) Gromov-Wasserstein
#    Reordena B -> A  (e X_B -> X_A)
# ---------------------------
def gw_or_fgw_match_B_to_A(A, B, X_A=None, X_B=None, epsilon=0.1, alpha=0.5, tol_identity=1e-6):
    n = A.shape[0]

    # Verifica se A ≈ B e atributos também
    same_adj = np.allclose(A, B, atol=tol_identity)
    same_attr = True
    if X_A is not None and X_B is not None:
        same_attr = np.allclose(X_A, X_B, atol=tol_identity)

    if same_adj and same_attr:
        pi = np.arange(n)
        B_perm = B.copy()
        X_B_perm = None if X_B is None else X_B.copy()
        T = np.eye(n)  # identidade
        return B_perm, X_B_perm, pi, T

    # Caso contrário, faz FGW/GW normalmente
    p = np.ones(n) / n
    q = np.ones(n) / n
    C_A = A.copy()
    C_B = B.copy()

    if X_A is not None and X_B is not None:
        M = ot.dist(X_A, X_B, metric='euclidean')**2
        T = ot.gromov.fused_gromov_wasserstein(M, C_A, C_B, p, q,
                                               loss_fun='square_loss',
                                               alpha=alpha,
                                               epsilon=epsilon)
    else:
        T = ot.gromov.gromov_wasserstein(C_A, C_B, p, q, loss_fun='square_loss', epsilon=epsilon)

    # Hungarian para permutação
    row_ind, col_ind = linear_sum_assignment(-T)
    pi = col_ind[np.argsort(row_ind)]
    B_perm = permute_matrix(B, pi)
    X_B_perm = None if X_B is None else permute_features(X_B, pi)
    #X_B_perm=X_B
    #B_perm=B
    return B_perm, X_B_perm, pi, T
# ---------------------------
# 3) Alinhamento espectral (em Laplacianos)
# ---------------------------
def align_laplacians_from_adjacency(A, B, k=None):
    L_A = to_laplacian(A)
    L_B = to_laplacian(B)

    eigvals_A, eigvecs_A = eigh(L_A)
    eigvals_B, eigvecs_B = eigh(L_B)

    if k is None:
        k = min(len(eigvals_A), len(eigvals_B))

    U_A = eigvecs_A[:, :k]
    U_B = eigvecs_B[:, :k]
    Lambda_A = np.diag(eigvals_A[:k])
    Lambda_B = np.diag(eigvals_B[:k])

    # Corrige sinais coluna a coluna
    for i in range(k):
        if np.dot(U_A[:, i], U_B[:, i]) < 0:
            U_B[:, i] *= -1

    # Procrustes ortogonal
    M = U_A.T @ U_B
    # Clean numerical garbage before SVD
    M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)

    try:
        Uo, _, Vt = svd(M, full_matrices=False)
        R_star = Uo @ Vt
    except np.linalg.LinAlgError:
        # Fallback: if SVD fails, just use identity (no extra rotation)
        R_star = np.eye(k, dtype=np.float64)

    U_B_aligned = U_B @ R_star
    #M = U_A.T @ U_B
    #Uo, _, Vt = svd(M)
    #R_star = Uo @ Vt
    #U_B_aligned = U_B @ R_star

    return Lambda_A, Lambda_B, U_A, U_B_aligned

# ---------------------------
# 4) Interpolação espectral
# ---------------------------
def interpolate_laplacians(Lambda_A, Lambda_B, U_A, U_B_aligned, gamma):
    Lambda_gamma= (1 - gamma) * Lambda_A + gamma * Lambda_B
    U_hat = (1 - gamma) * U_A + gamma * U_B_aligned
    U_gamma, _ = qr(U_hat, mode='economic')

    L_gamma = U_gamma @ Lambda_gamma @ U_gamma.T
    L_gamma = 0.5 * (L_gamma + L_gamma.T)  # simetriza

    ### Reconstrói adjacência aproximada mantendo simetria
    #A_alpha = np.maximum(0, -L_alpha + np.diag(np.diag(L_alpha)))
    #np.fill_diagonal(A_alpha, 0.0)


    return L_gamma, U_gamma, Lambda_gamma

# ---------------------------
# 5) Interpolação de atributos
# ---------------------------
def interpolate_node_features(X_A, X_B_aligned, U_A, U_B_aligned, U_alpha, gamma, method='node'):
    if X_A is None or X_B_aligned is None:
        return None
    if method == 'node':
        # mantém identidade se X_A == X_B_aligned
        return (1 - gamma) * X_A + gamma * X_B_aligned
  

def precompute_sorted_y(y_values):
    y = np.asarray(y_values).reshape(-1)
    order = np.argsort(y)      # indices sorted by y
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    return y, order, inv_order

def get_k_neighbors_in_y(i, order, inv_order, k):
    """
    Return up to k neighbors of index i in target space |y_i - y_j|,
    using the sorted order (no N×N matrix).
    """
    n = len(order)
    pos = inv_order[i]  # position of i in the sorted list
    neighbors = []
    left = pos - 1
    right = pos + 1

    # Alternate left/right until we have k or run out
    while len(neighbors) < k and (left >= 0 or right < n):
        if left >= 0:
            neighbors.append(order[left])
            left -= 1
            if len(neighbors) == k:
                break
        if right < n:
            neighbors.append(order[right])
            right += 1

    return neighbors


# ===========================
# 6. Exemplo completo de uso
# ===========================
# A, B: matrizes adjacência
# X_A, X_B: atributos dos nós (n x d)

# ===========================
# 6. Example complete usage
# ===========================
def interpolate_graphs(indexA, indexB,graph_adjacences,graphs,gamma=0.1,alpha=0.5):
    node_feat_aug=[]
    laplacians_aug=[]
    for i in range(3):
        X_A=graphs[indexA]['node_feat']
        X_B=graphs[indexB]['node_feat']
       
        A=graph_adjacences[indexA][i]
        B=graph_adjacences[indexB][i]
        yA=graphs[indexA]['y']
        yB=graphs[indexB]['y']
        
        # 1. Padroniza grafos
        A_pad, B_pad, X_A_pad, X_B_pad = pad_graphs(A, B, X_A, X_B)
        
        # 2. Matching via GW
        B_perm, X_B_perm, pi, T = gw_or_fgw_match_B_to_A(A_pad, B_pad, X_A_pad, X_B_pad, epsilon=0.1, alpha=alpha)
        
        # 3. Decomposição espectral e alinhamento
        Lambda_A, Lambda_B, U_A, U_B_aligned = align_laplacians_from_adjacency(A_pad, B_perm, k=X_A.shape[0])

        # 4. Interpolação Laplaciano
        
        L_gamma, U_gamma, Lambda_gamma = interpolate_laplacians(Lambda_A, Lambda_B, U_A, U_B_aligned, gamma)

        # 5. Interpolação de atributos e projeção
        X_gamma_node = interpolate_node_features(X_A_pad, X_B_perm, U_A, U_B_aligned, U_gamma, gamma, method='node')
        
       
        node_feat_aug.append(X_gamma_node)
        laplacians_aug.append(np.round(L_gamma).astype(int))
    edge_index, edge_attr = reconstruct_graph_from_laplacians(laplacians_aug)
    yaug=(1-gamma)*yA+gamma*yB
    edge_attr-=1
    graph_aug={
    'edge_index':edge_index,
    'edge_feat':edge_attr,
    'node_feat':np.mean(node_feat_aug, axis=0).astype(int),
    'y':yaug,
    }
    return graph_aug
    
def augment_data_qm9(train_set, perc,gamma=0.1,alpha=0.5,dict_config_abla=None):
    graphs=[]
    y_values=[]
    for graph in train_set:
        graphs.append({
            'edge_index': graph.edge_index.numpy(),
            'edge_feat': graph.edge_attr.numpy(),
            'node_feat':graph.x.numpy(),
            'y':graph.y.item(),
        })
        y_values.append(graph.y.item())
 
    y_values = np.array(y_values).reshape(-1, 1)

    y_flat, order, inv_order = precompute_sorted_y(y_values)
    
    _, adjacences=get_adjacences(graphs)

    n=len(train_set)
    
    perc_aug=perc
    S = int(n * perc_aug)             # total number of augmented samples you want
    
    kde = KernelDensity(kernel='gaussian', bandwidth=0.5).fit(y_values.reshape(-1, 1))
    log_density = kde.score_samples(y_values.reshape(-1, 1))
    density=np.exp(log_density)
    
    weights=1.0/density
    weights = weights / weights.sum()

    quant_aug = np.random.multinomial(S, weights)
    

    graphs_augmentations=[]
    smiles_augmentations=[]
    y_augmentations=[]
    
    for i in range(n):
        quant = quant_aug[i]
        
        if quant == 0:
            continue
       
        candidate_neighbors = get_k_neighbors_in_y(
        i, order, inv_order, k=min(n-1, quant * 30) ## Or 100 
        )

        g_aug, s_aug, y_aug = [], [], []
        for indexB in candidate_neighbors:
            if len(s_aug) >= quant:
                break

            graph_aug = interpolate_graphs(i, indexB, adjacences, graphs, gamma, alpha)
            try:
                smile_aug = graph2smiles(graph_aug)
            except Exception:
                continue  # skip this bad augmentation

            s_aug.append(smile_aug)
            y_aug.append(graph_aug['y'])
            g_aug.append(graph_aug)

        graphs_augmentations.extend(g_aug)
        smiles_augmentations.extend(s_aug)
        y_augmentations.extend(y_aug)

    aug_data={
        "smiles":smiles_augmentations,
        "y":y_augmentations
    }
    graphs_augmentations=graphs+graphs_augmentations 
    
    
    final_graphs=[]
    for graph in graphs_augmentations:
        data=Data(x=torch.tensor(graph['node_feat'], dtype=torch.float), edge_index=torch.tensor(graph['edge_index'], dtype=torch.long), edge_attr=torch.tensor(graph['edge_feat'], dtype=torch.float), y=torch.tensor([graph['y']], dtype=torch.float)) 
        final_graphs.append(data)

    return final_graphs ,aug_data 

def augment_data(train_set, perc):
    graphs=[]
    y_values=[]
    for graph in train_set:
        graphs.append({
            'edge_index': graph.edge_index.numpy(),
            'edge_feat': graph.edge_attr.numpy(),
            'node_feat':graph.x.numpy(),
            'y':graph.y.item(),
        })
        y_values.append(graph.y.item())
 
    y_values=np.array(y_values).reshape(-1, 1)
    
    distance_matrix = np.abs(y_values - y_values.T)
    
    _, adjacences=get_adjacences(graphs)

    n=len(train_set)
    perc_aug=perc
    kde = KernelDensity(kernel='gaussian', bandwidth=0.5).fit(y_values.reshape(-1, 1))
    log_density = kde.score_samples(y_values.reshape(-1, 1))
    density=np.exp(log_density)
    weights=1.0/density
    weights = weights / weights.sum()
    quant_aug=[round(weights[i]*(n*perc_aug)) for i in range(n)]


    #indices_=np.random.choice(n,int((n*perc_aug)))
    #quant_aug=[1.0 if j in indices_ else 0.0 for j in range(n)]
    

    graphs_augmentations=[]
    smiles_augmentations=[]
    y_augmentations=[]
    for i in range(0,n):
        
        closest_idx, closest_graph = get_sorted_graphs_by_distance(i, distance_matrix, graphs)
        quant=quant_aug[i] 
        j=0
        g_aug=[]
        s_aug=[]
        y_aug=[]
        while (len(s_aug)<quant) and (j<n-1) and quant!=0:
            
            indexB=closest_idx[j]
            
            graph_aug=interpolate_graphs(i,indexB,adjacences,graphs) #428,369
            
            try:
                smile_aug=graph2smiles(graph_aug)
                s_aug.append(smile_aug)
                y_aug.append(graph_aug['y'])
                g_aug.append(graph_aug)
                j+=1
            except:
                j+=1
        graphs_augmentations.extend(g_aug)
        smiles_augmentations.extend(s_aug)
        y_augmentations.extend(y_aug)

    aug_data={
        "smiles":smiles_augmentations,
        "y":y_augmentations
    }
    graphs_augmentations=graphs+graphs_augmentations 
    
    
    final_graphs=[]
    for graph in graphs_augmentations:
        data=Data(x=torch.tensor(graph['node_feat'], dtype=torch.float), edge_index=torch.tensor(graph['edge_index'], dtype=torch.long), edge_attr=torch.tensor(graph['edge_feat'], dtype=torch.float), y=torch.tensor([graph['y']], dtype=torch.float)) 
        final_graphs.append(data)

    return final_graphs ,aug_data 
