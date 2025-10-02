# Spectral Target-Aware Graph Augmentation (SPECTRA)

This repository provides the implementation of **SPECTRA**, a spectral-domain augmentation framework for **imbalanced molecular property regression**.

Graph-structured data is ubiquitous in drug discovery and materials science, but property distributions are often highly imbalanced — rare yet scientifically valuable compounds are underrepresented. SPECTRA interpolates molecular graph Laplacian spectra and node features to generate *chemically valid* molecules in low-density regions, improving predictive accuracy in rare regimes without harming performance in well-represented areas.

![SPECTRA Pipeline](docs/SPECTRA.png)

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

This will run standard cross-validation 

```
python main.py
```
