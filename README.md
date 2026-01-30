# Spectral Target-Aware Graph Augmentation (SPECTRA)

This repository provides the implementation of **SPECTRA**, a spectral-domain augmentation framework for **imbalanced molecular property regression**.

Graph-structured data is ubiquitous in drug discovery and materials science, but property distributions are often highly imbalanced — rare yet scientifically valuable compounds are underrepresented. SPECTRA interpolates molecular graph Laplacian spectra and node features to generate *chemically valid* molecules in low-density regions, improving predictive accuracy in rare regimes without harming performance in well-represented areas.

![SPECTRA Pipeline](SPECTRA2.png)

---

## 🛠️ Requirements

We recommend a fresh environment:

```bash
conda create -n spectra python=3.10 -y
conda activate spectra
# PyTorch: choose the right CUDA build for your system if you have a GPU
pip install torch torch-geometric
pip install rdkit-pypi ogb scikit-learn pandas numpy scipy matplotlib
```
## 🚀 Usage

### Run Cross Validation
This will run standard cross-validation 

```
python main.py
```

### Augment Data with SPECTRA
To create molecules from underrepresented regions of the dataset:

```
from utils import smiles2graph,augment_data, augment_data_qm9

def load_dataset_from_csv(csv_file: str, target_col: str) -> Tuple[List[Data], int]:
    df = pd.read_csv(csv_file)
    data_list = []
    for _, row in df.iterrows():
        data = smiles2graph(row['smiles'], row[target_col])
        data_list.append(data)
 
    # Infer number of node features from first molecule
    num_node_features = data_list[0].x.shape[1] if len(data_list) > 0 else 0
    return data_list, num_node_features

dataset, in_dim = load_dataset_from_csv(dataset_path, target_col=target)
alpha=0.1 ##default
perc=0.1 ##depending of the dataset
_,smiles_augmented=augment_data(dataset,perc,alpha) # if qm9 dataset use augment_data_qm9

```

## 🧪Datasets

- [x] Lipo
- [x] ESOL
- [x] FreeSolv
- [x] QM9
