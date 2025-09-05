import numpy as np
import random
import torch
import scipy
import scanpy as sc
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from sklearn.metrics import pairwise_distances
from sklearn.neighbors import kneighbors_graph


# ====================== Data Preprocessing ======================

def normalize_protein(x: np.ndarray) -> np.ndarray:
    """
    Normalize protein expression values using log1p scaling.
    """
    s = np.sum(np.log1p(x[x > 0]))
    exp = np.exp(s / len(x))
    return np.log1p(x / exp)


def target_distribution(q: torch.Tensor) -> torch.Tensor:
    """
    Compute target distribution (commonly used in DEC clustering).
    """
    weight = q ** 2 / q.sum(0)
    return (weight.T / weight.sum(1)).T


def preprocess(adata, modality: str):
    """
    Preprocess AnnData object depending on the modality.

    modality options:
        - 'rna' / 'atac'
        - 'processed'
        - 'protein'
        - 'metabolite'
    """
    adata.var_names_make_unique()

    if modality in ['rna', 'atac']:
        sc.pp.filter_genes(adata, min_cells=10)
        sc.pp.log1p(adata)
        return adata.X.A if scipy.sparse.issparse(adata.X) else adata.X

    elif modality == 'processed':
        return adata.X.A if scipy.sparse.issparse(adata.X) else adata.X

    elif modality == 'protein':
        arr = adata.X.A if scipy.sparse.issparse(adata.X) else np.array(adata.X)
        adata.X = np.apply_along_axis(normalize_protein, 1, arr)
        return adata.X

    elif modality == 'metabolite':
        sc.pp.log1p(adata)
        return adata.X.A if scipy.sparse.issparse(adata.X) else adata.X

    else:
        raise ValueError(f"Unsupported modality: {modality}")


# ====================== Similarity Calculation ======================

def calculate_affinity(X: np.ndarray, sig: float = 30, sparse: bool = False, neighbors: int = 100):
    """
    Compute affinity matrix using either RBF kernel or kNN graph.
    """
    if not sparse:
        dist = pairwise_distances(X)
        affinity = np.exp(-(dist ** 2) / (2 * (sig ** 2)))
        return affinity
    else:
        dist = kneighbors_graph(X, n_neighbors=neighbors, mode='distance')
        dist.data = np.exp(-(dist.data ** 2) / (2 * (sig ** 2)))
        dist.eliminate_zeros()
        return dist


# ====================== Colormap Functions ======================

def cmap_tab20(x: int):
    cmap = plt.get_cmap('tab20')
    x = x % 20
    x = (x // 10) + (x % 10) * 2
    return cmap(x)


def cmap_tab30(x: int):
    n_base, n_max = 20, 30
    brightness = (0.7,) * 3 + (1.0,)
    isin_base = (x < n_base)[..., np.newaxis]
    isin_extended = ((x >= n_base) & (x < n_max))[..., np.newaxis]
    isin_beyond = (x >= n_max)[..., np.newaxis]

    color = (
        isin_base * cmap_tab20(x)
        + isin_extended * cmap_tab20(x - n_base) * brightness
        + isin_beyond * (0.0, 0.0, 0.0, 1.0)
    )
    return color


def cmap_tab70(x: int):
    cmap_base = cmap_tab30
    brightness = np.array([0.5] * 3 + [1.0])

    colors = [
        cmap_base(x),
        1 - (1 - cmap_base(x - 20)) * brightness,
        cmap_base(x - 20) * brightness,
        1 - (1 - cmap_base(x - 40)) * brightness ** 2,
        cmap_base(x - 40) * brightness ** 2,
        [0.0, 0.0, 0.0, 1.0],
    ]

    x = x[..., np.newaxis]
    isin = [
        (x < 30),
        (30 <= x) & (x < 40),
        (40 <= x) & (x < 50),
        (50 <= x) & (x < 60),
        (60 <= x) & (x < 70),
        (x >= 70),
    ]

    return np.sum([mask * col for mask, col in zip(isin, colors)], axis=0)


# ====================== Visualization ======================

def plot_on_histology(clusters, locs, im, scale, s: int = 10, save_path: str = None):
    """
    Visualize clusters on top of histology image.
    """
    locs = (locs * scale).round().astype(int)

    im = im[
        (locs['4'].min() - 10):(locs['4'].max() + 10),
        (locs['5'].min() - 10):(locs['5'].max() + 10)
    ]

    locs = locs - locs.min() + 10
    cmap = mcolors.ListedColormap(
        [plt.cm.tab20(i / len(np.unique(clusters))) for i in range(len(np.unique(clusters)))]
    )

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(im, alpha=0.7)
    scatter = ax.scatter(x=locs['5'], y=locs['4'], c=clusters, cmap=cmap, s=s)

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_color('black')

    if save_path:
        plt.savefig(save_path, format='svg', bbox_inches='tight')

    return scatter


# ====================== Utility ======================

def tfidf(X):
    """
    TF-IDF normalization (following Seurat v3).
    """
    idf = X.shape[0] / X.sum(axis=0)
    if scipy.sparse.issparse(X):
        tf = X.multiply(1 / X.sum(axis=1))
        return tf.multiply(idf)
    else:
        tf = X / X.sum(axis=1, keepdims=True)
        return tf * idf


def set_random_seed(seed: int = 100):
    """
    Set random seed for reproducibility.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
