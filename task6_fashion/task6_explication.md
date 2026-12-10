# Clustering Fashion-MNIST: Core Concepts and How the Script Applies Them

This document explains the main machine-learning concepts behind `task6_fashion/cluster.py` and, for each one, shows exactly where and how the script puts it into practice.

---

## 1. Unsupervised clustering

**Concept.** Clustering is the task of grouping data points so that points in the same group are more similar to each other than to points in other groups. It is *unsupervised*: the algorithm never sees class labels during fitting. The label structure only enters afterwards, when we ask "do the discovered groups correspond to the real categories?"

**In the script.** The dataset is Fashion-MNIST: 60,000 training and 10,000 test grayscale 28×28 images across 10 garment classes (T-shirt, Trouser, Pullover, …). The script treats the problem as a genuine unsupervised one:

- Labels (`y_tr`, `y_te`) are loaded but **only ever passed to scoring and plotting functions**, never to `fit` calls.
- `K = 10` clusters is a hyperparameter, not a peek at the labels — and Section 10 shows the script even re-selecting K with a label-free criterion.

The evaluation protocol is explicit in the module docstring: models are fitted on the 60,000 train images; "train" and "test" scores come from the cluster assignments of each split.

---

## 2. Feature representations (the "embedding" stage)

Raw pixels are a poor input for clustering: in 784 dimensions, Euclidean distances concentrate (all points look roughly equidistant), and pixel-level similarity does not track semantic similarity (a shirt and a coat can share edge patterns). The script therefore compares four representations.

### 2.1 Raw pixels (baseline)

**Concept.** Use the 784 pixel values directly as the feature vector. Everything (distances, variances) is computed in this high-dimensional space.

**In the script.** `load_data()` flattens each image to `(N, 784)` float32 in [0, 1]. The baseline run is:

```python
run_fitted("kmeans_raw", x_tr, x_te, y_tr, y_te, km, 0.0, {"features": "pixels"})
```

This is the reference point every embedding is measured against.

### 2.2 PCA — linear dimensionality reduction

**Concept.** Principal Component Analysis finds orthogonal directions of maximum variance and projects the data onto the top few of them. It is linear, fast, deterministic, and denoises by discarding low-variance directions.

**In the script.** `PCA(50, random_state=SEED)` is fitted **on the training set only**, then used to `transform` both splits (train-fit / test-transform, which respects the protocol). The cumulative explained variance is printed so you can see how much information 50 components keep. Three downstream uses:

- a **dimension sweep**: K-Means on PCA-2, PCA-10 and PCA-50 to see how retained variance affects cluster purity;
- a **full-covariance Gaussian Mixture** on PCA-10 (full covariance in 784-d would be numerically infeasible and singular — PCA-10 makes it tractable);
- **Ward clustering** on PCA-50.

### 2.3 UMAP — nonlinear manifold embedding

**Concept.** UMAP builds a fuzzy graph of nearest neighbors and optimizes a low-dimensional layout that preserves that local topology. It is nonlinear, handles both local and global structure, supports different distance metrics, and can `transform` new points into the existing embedding.

**In the script.** Two UMAPs (euclidean and cosine metric), each with `n_components=10, n_neighbors=15, min_dist=0.0`:

- `min_dist=0.0` packs neighboring points tightly, which produces compact, well-separated blobs — deliberately cluster-friendly.
- Fitted on train via `umap.UMAP(...).fit(x_tr)`; test images are mapped with `reducer.transform(x_te)`.
- Each embedding feeds **four clusterers**: K-Means and GMM (train-fit), HDBSCAN and Ward (test-fit).
- A separate **2-D UMAP** (`min_dist=0.1`) is computed purely for the scatter plots, since 10-D cannot be drawn. It is explicitly a visualization, not the space being clustered.

### 2.4 Convolutional autoencoder — learned embedding

**Concept.** An autoencoder is a neural network trained to reconstruct its input through a narrow bottleneck; the bottleneck activations form a compressed, learned representation. A *convolutional* autoencoder preserves spatial structure via convolutions, which suits images.

**In the script.** `ConvAutoencoder`:

- **Encoder**: two stride-2 convolutions (1→16→32 channels, 28×28 → 14×14 → 7×7) with ReLU, then a linear layer down to a **32-dimensional latent vector**.
- **Decoder**: mirrors the encoder (linear up, two transposed convolutions, sigmoid) to reconstruct the image.
- **Training** (`train_autoencoder`): MSE reconstruction loss, Adam (lr 1e-3), batch size 256, 15 epochs — purely on train images, no labels involved.
- **`encode`**: runs only the encoder (under `torch.no_grad()`) to produce 32-d embeddings for train and test, which then feed K-Means and GMM.

This represents the "learned nonlinear features" alternative to PCA (linear) and UMAP (graph-based).

---

## 3. The clustering algorithms

### 3.1 K-Means

**Concept.** Alternates between (a) assigning each point to its nearest centroid and (b) moving each centroid to the mean of its assigned points, until convergence. Assumes roughly spherical, equally sized clusters. Requires K upfront and is **inductive**: it can `predict` clusters for new points.

**In the script.** `KMeans(K, n_init=10, random_state=SEED)` — 10 random restarts to avoid bad local minima. Used on raw pixels, PCA-{2,10,50}, UMAP-10 (both metrics), and the AE embedding. Because it has `predict`, it is fitted on train and evaluated on both splits via `run_fitted`.

### 3.2 Gaussian Mixture Model (GMM)

**Concept.** A probabilistic model: the data is assumed to come from a weighted mixture of K multivariate Gaussians, fitted by Expectation-Maximization. Unlike K-Means it gives soft assignments and can model elliptical clusters (with `covariance_type="full"`).

**In the script.** `GaussianMixture(K, covariance_type="full", random_state=SEED)` applied to PCA-10, both UMAP-10 embeddings, and the AE embedding. Full covariance in the original 784-d would be singular, which is exactly why GMM runs only on reduced features. It is inductive (has `predict`), so it uses the train-fit protocol.

### 3.3 Ward agglomerative clustering

**Concept.** Hierarchical, bottom-up clustering: start with each point as its own cluster and repeatedly merge the pair whose merge least increases total within-cluster variance (Ward's criterion). Produces a dendrogram; cutting at K clusters gives the partition. It is **transductive**: there is no `predict` for unseen points.

**In the script.** `AgglomerativeClustering(K, linkage="ward")` on PCA-50 and both UMAP-10 embeddings. Since it cannot assign new points, it is fitted directly on the test embeddings and logged with the special split `"test_fit"` — making clear these are not out-of-sample results.

### 3.4 HDBSCAN

**Concept.** Density-based clustering: an extension of DBSCAN that varies the density threshold, finding clusters of varying density and leaving low-density points as **noise** (label −1). It needs no K and makes no shape assumptions, but is also transductive.

**In the script.** `HDBSCAN(min_cluster_size=50)` on both UMAP-10 embeddings (UMAP's compact manifolds are its ideal habitat). Fitted on test embeddings, logged as `"test_fit"`. The −1 noise labels get special treatment in the metrics (Section 4.3).

---

## 4. Evaluation metrics

### 4.1 Adjusted Rand Index (ARI)

**Concept.** Counts pairs of points placed together or apart consistently by the clustering and the ground truth, then corrects for chance. Range ≈ [0, 1] for useful clusterings (can go slightly negative): 0 ≈ random, 1 = perfect. Invariant to label permutations.

**In the script.** `adjusted_rand_score(labels_true, labels_pred)` in `scores()`, computed per split and logged as the `ari` metric row.

### 4.2 Normalized Mutual Information (NMI)

**Concept.** Measures how much information the cluster assignment shares with the class labels, normalized to [0, 1]. Like ARI it is permutation-invariant, but it is based on information theory rather than pair counting and is slightly more forgiving of many small clusters.

**In the script.** `normalized_mutual_info_score(labels_true, labels_pred)` in `scores()`, logged as `nmi`.

### 4.3 Silhouette score

**Concept.** A purely **unsupervised** quality measure: for each point, compare (a) mean distance to its own cluster versus (b) mean distance to the nearest other cluster. Range [−1, 1]; higher means compact, well-separated clusters. Because it needs only the features and the labels the clusterer produced, it can guide model and K selection without ground truth.

**In the script.** `silhouette_score(features, labels, sample_size=10_000, random_state=SEED)` — computed on the same embedding the clusterer used, subsampled for speed. Two subtleties:

- It is only computed if there are ≥ 2 non-noise clusters.
- `mask = labels_pred >= 0` excludes **HDBSCAN noise points** from silhouette, while NMI and ARI keep them as their own implicit "cluster". This is a documented caveat when comparing HDBSCAN to the other methods.

### 4.4 Contingency table (visual "confusion" analysis)

**Concept.** Since cluster indices are arbitrary, a confusion matrix is meaningless; instead one builds a contingency table: rows = true classes, columns = clusters, each cell = the fraction of that true class falling in that cluster.

**In the script.** `plot_confusion()` builds exactly this (skipping noise points), normalizes by row, and renders a heatmap. It exposes the classic Fashion-MNIST difficulties: T-shirt / Pullover / Coat / Shirt tend to merge, while Sandal / Sneaker / Ankle boot separate cleanly.

---

## 5. Experimental protocol: two fitting regimes

The script encodes the difference between **inductive** and **transductive** methods in two runner functions:

| Function | Used by | Fits on | Logs split |
|---|---|---|---|
| `run_fitted` | K-Means, GMM | train embeddings; `predict` on both splits | `train`, `test` |
| `run_fit_on_test` | Ward, HDBSCAN | test embeddings directly (`fit_predict`) | `test_fit` |

Other protocol details:

- **Label hygiene**: true labels reach only the scorers and plotters.
- **Fair timing**: each logged `duration_seconds` includes the embedding step (`seconds_embed`), so a UMAP+K-Means pipeline and raw-pixel K-Means are comparable end-to-end.
- **Logging**: `log()` writes one CSV row *per metric* (nmi, ari, silhouette) with task, seed, split, score, duration, and the full config dict (method + feature type + hyperparameters) to `results/task6/task6_fashion.csv`.

---

## 6. Choosing K without labels

**Concept.** In a real unsupervised setting you cannot use the class count (or accuracy) to pick K. The standard tool is the **elbow / silhouette curve**: run the clusterer for a range of K and pick the K maximizing the unsupervised score.

**In the script.** On the euclidean UMAP-10 *train* embedding, K-Means is run for K = 2…15 (`n_init=5`), silhouette is computed for each K on a 10,000-point sample, and results are plotted (`task6_silhouette_vs_k.png`) and saved as JSON. The plot title states the criterion: "K selection, K-Means on UMAP-10 (train)" — no labels involved.

---

## 7. Reproducibility and plumbing

- `set_seed(SEED)` with `SEED = 0` and explicit `random_state=SEED` in K-Means, GMM, PCA, UMAP, and silhouette sampling make runs comparable. (Caveat: UMAP's `transform` step retains some stochasticity even with a fixed seed.)
- `PhaseTimer` wraps the data-loading phase; per-run durations are attached to every logged result.
- `set_style()` and `new_figure(...)` come from the shared `common` module, giving all figures consistent axes, labels (with `yunit="unitless"` for score axes), titles, and export to `results/task6/`.
- Run with: `uv run python -m task6_fashion.cluster`.

---

## 8. Concept-to-code map (summary)

| Concept | In the script |
|---|---|
| Unsupervised clustering | No labels in any `fit`; labels only in `scores()` and plots |
| Raw-pixel baseline | `run_fitted("kmeans_raw", x_tr, x_te, ...)` |
| PCA | `PCA(50).fit(x_tr)`; sweep dims 2/10/50; host for GMM and Ward |
| UMAP | 10-D embeddings (euclidean/cosine, `min_dist=0.0`); 2-D UMAP for plots only |
| Conv autoencoder | `ConvAutoencoder`, 32-d latent, MSE, 15 epochs; `encode()` |
| K-Means | `KMeans(10, n_init=10)`; train-fit, predict both splits |
| GMM | `GaussianMixture(10, covariance_type="full")` on reduced features |
| Ward | `AgglomerativeClustering(10, linkage="ward")`; test-fit split |
| HDBSCAN | `HDBSCAN(min_cluster_size=50)`; noise label −1; test-fit split |
| ARI / NMI | `adjusted_rand_score`, `normalized_mutual_info_score` |
| Silhouette | sampled (10k), computed on the embedding, noise excluded |
| Contingency analysis | `plot_confusion()` row-normalized heatmap |
| Inductive vs transductive | `run_fitted` vs `run_fit_on_test` (`test_fit` split) |
| Unsupervised K selection | silhouette vs K curve, K = 2…15, saved as plot + JSON |