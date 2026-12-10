"""Task 6: clustering Fashion-MNIST (70 000 grayscale 28x28 images, 784 pixel
features in [0, 1], 10 garment classes).

Objective: unsupervised partition of the images into K clusters, judged
afterwards against the held-out labels (never used for fitting) with NMI and
ARI, plus the unsupervised silhouette score.

Protocol: models are fitted on the 60 000 train images; "train" and "test"
scores come from the cluster assignments of the train images and of the 10 000
test images (predicted / transformed with the fitted pipeline). Methods
without an out-of-sample ``predict`` (Ward, HDBSCAN) are fitted directly on
the test images and logged with split ``test_fit``.

Compared pipelines: raw pixels, PCA, UMAP (euclidean / cosine) and a
convolutional-autoencoder embedding, each followed by K-Means, a Gaussian
mixture, Ward agglomerative clustering or HDBSCAN.

Run: ``uv run python -m task6_fashion.cluster``
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from torch import nn
from torchvision import datasets

from common import PhaseTimer, log_result, new_figure, set_seed, set_style

SEED = 0
K = 10
DATA_DIR = "task6_fashion/data"
RESULTS_CSV = "results/task6/task6_fashion.csv"
FIGURES_DIR = Path("results/task6")
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]  # fmt: skip
SILHOUETTE_SAMPLE = 10_000
AE_EPOCHS = 15
AE_LATENT = 32


def load_data():
    def load(train: bool):
        ds = datasets.FashionMNIST(DATA_DIR, train=train, download=True)
        return ds.data.numpy().reshape(len(ds), -1).astype(np.float32) / 255.0, ds.targets.numpy()

    (x_tr, y_tr), (x_te, y_te) = load(True), load(False)
    return x_tr, y_tr, x_te, y_te


class ConvAutoencoder(nn.Module):
    def __init__(self, latent: int = AE_LATENT) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),  # 14x14
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),  # 7x7
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, latent),
        )  # fmt: skip
        self.decoder = nn.Sequential(
            nn.Linear(latent, 32 * 7 * 7), nn.ReLU(),
            nn.Unflatten(1, (32, 7, 7)),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid(),
        )  # fmt: skip

    def forward(self, x):
        return self.decoder(self.encoder(x))


def train_autoencoder(x_tr: np.ndarray) -> ConvAutoencoder:
    model = ConvAutoencoder()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    data = torch.from_numpy(x_tr).view(-1, 1, 28, 28)
    for epoch in range(AE_EPOCHS):
        perm = torch.randperm(len(data))
        total = 0.0
        for i in range(0, len(data), 256):
            batch = data[perm[i : i + 256]]
            loss = nn.functional.mse_loss(model(batch), batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        print(f"  AE epoch {epoch + 1}/{AE_EPOCHS} train MSE {total / len(data):.5f}")
    return model.eval()


def encode(model: ConvAutoencoder, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model.encoder(torch.from_numpy(x).view(-1, 1, 28, 28)).numpy()


def scores(features, labels_true, labels_pred) -> dict[str, float]:
    mask = labels_pred >= 0  # HDBSCAN noise = -1: kept in NMI/ARI as its own label
    out = {
        "nmi": normalized_mutual_info_score(labels_true, labels_pred),
        "ari": adjusted_rand_score(labels_true, labels_pred),
    }
    if len(set(labels_pred[mask])) > 1:
        out["silhouette"] = silhouette_score(
            features[mask], labels_pred[mask], sample_size=min(SILHOUETTE_SAMPLE, mask.sum()),
            random_state=SEED,
        )
    return out


def log(name, split, sc, seconds, config):
    for metric, value in sc.items():
        log_result(
            RESULTS_CSV, task="task6_fashion", seed=SEED, split=split, metric=metric,
            score=float(value), duration_seconds=seconds, config={"method": name, **config},
        )  # fmt: skip
    print(f"{name:32s} {split:9s} " + " ".join(f"{k}={v:.3f}" for k, v in sc.items()))


def run_fitted(name, embed_tr, embed_te, y_tr, y_te, make_model, seconds_embed, config):
    """Fit a clusterer with ``predict`` on train embeddings, score both splits."""
    t = time.perf_counter()
    model = make_model().fit(embed_tr)
    seconds = seconds_embed + time.perf_counter() - t
    pred_tr, pred_te = model.predict(embed_tr), model.predict(embed_te)
    log(name, "train", scores(embed_tr, y_tr, pred_tr), seconds, config)
    log(name, "test", scores(embed_te, y_te, pred_te), seconds, config)
    return pred_te


def run_fit_on_test(name, embed_te, y_te, clusterer, seconds_embed, config):
    t = time.perf_counter()
    pred = clusterer.fit_predict(embed_te)
    log(name, "test_fit", scores(embed_te, y_te, pred), seconds_embed + time.perf_counter() - t, config)
    return pred


def plot_embedding(coords, labels, title, filename, names=None):
    fig, ax = new_figure("UMAP dimension 1", "UMAP dimension 2", title=title)
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=2)
    handles, _ = sc.legend_elements()
    ax.legend(handles, names or [str(i) for i in range(len(handles))], fontsize=6,
              markerscale=1, loc="best", ncol=2)  # fmt: skip
    ax.grid(False)
    fig.savefig(FIGURES_DIR / filename, bbox_inches="tight")


def plot_confusion(y_true, y_pred, title, filename):
    """Contingency table: share of each true class falling in each cluster."""
    table = np.zeros((10, K))
    for t, p in zip(y_true, y_pred, strict=True):
        if p >= 0:
            table[t, p] += 1
    table /= table.sum(axis=1, keepdims=True)
    fig, ax = new_figure("cluster index", "true class", title=title)
    im = ax.imshow(table, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set_xticks(range(K))
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="fraction of true class (unitless)")
    fig.savefig(FIGURES_DIR / filename, bbox_inches="tight")


def main() -> None:
    import umap

    set_seed(SEED)
    set_style()
    timer = PhaseTimer()
    with timer.phase("load"):
        x_tr, y_tr, x_te, y_te = load_data()
    print(f"train {x_tr.shape}, test {x_te.shape}")

    km = lambda: KMeans(K, n_init=10, random_state=SEED)  # noqa: E731
    gmm = lambda: GaussianMixture(K, covariance_type="full", random_state=SEED)  # noqa: E731

    # Raw pixels (euclidean) baseline
    run_fitted("kmeans_raw", x_tr, x_te, y_tr, y_te, km, 0.0, {"features": "pixels"})

    # PCA: dimensionality sweep for K-Means, then GMM at the chosen size
    t = time.perf_counter()
    pca = PCA(50, random_state=SEED).fit(x_tr)
    pca_seconds = time.perf_counter() - t
    print(f"PCA(50) explained variance (train): {pca.explained_variance_ratio_.sum():.3f}")
    p_tr, p_te = pca.transform(x_tr), pca.transform(x_te)
    for dim in (2, 10, 50):
        run_fitted(f"kmeans_pca{dim}", p_tr[:, :dim], p_te[:, :dim], y_tr, y_te, km,
                   pca_seconds, {"features": f"pca{dim}"})  # fmt: skip
    run_fitted("gmm_pca10", p_tr[:, :10], p_te[:, :10], y_tr, y_te, gmm, pca_seconds,
               {"features": "pca10", "covariance": "full"})  # fmt: skip
    run_fit_on_test("ward_pca50", p_te, y_te, AgglomerativeClustering(K, linkage="ward"),
                    pca_seconds, {"features": "pca50", "linkage": "ward"})  # fmt: skip

    # UMAP embeddings
    umap_runs = {}
    for metric in ("euclidean", "cosine"):
        t = time.perf_counter()
        reducer = umap.UMAP(n_components=10, n_neighbors=15, min_dist=0.0, metric=metric,
                            random_state=SEED).fit(x_tr)  # fmt: skip
        seconds = time.perf_counter() - t
        u_tr, u_te = reducer.embedding_, reducer.transform(x_te)
        umap_runs[metric] = (u_tr, u_te, seconds)
        cfg = {"features": f"umap10_{metric}", "n_neighbors": 15, "min_dist": 0.0}
        pred = run_fitted(f"kmeans_umap10_{metric}", u_tr, u_te, y_tr, y_te, km, seconds, cfg)
        run_fitted(f"gmm_umap10_{metric}", u_tr, u_te, y_tr, y_te, gmm, seconds, cfg)
        run_fit_on_test(f"hdbscan_umap10_{metric}", u_te, y_te,
                        HDBSCAN(min_cluster_size=50), seconds, cfg)  # fmt: skip
        run_fit_on_test(f"ward_umap10_{metric}", u_te, y_te,
                        AgglomerativeClustering(K, linkage="ward"), seconds, cfg)  # fmt: skip
        if metric == "euclidean":
            best_pred = pred

    # Autoencoder embedding
    t = time.perf_counter()
    ae = train_autoencoder(x_tr)
    ae_seconds = time.perf_counter() - t
    a_tr, a_te = encode(ae, x_tr), encode(ae, x_te)
    cfg = {"features": f"autoencoder{AE_LATENT}", "epochs": AE_EPOCHS}
    run_fitted("kmeans_ae", a_tr, a_te, y_tr, y_te, km, ae_seconds, cfg)
    run_fitted("gmm_ae", a_tr, a_te, y_tr, y_te, gmm, ae_seconds, cfg)

    # Visualisations on the test set (2-D UMAP only for plotting)
    viz = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(x_te)
    plot_embedding(viz, y_te, "Fashion-MNIST test set, true labels", "task6_umap_true_labels.png", CLASS_NAMES)
    plot_embedding(viz, best_pred, "Fashion-MNIST test set, K-Means (UMAP-10) clusters", "task6_umap_kmeans_clusters.png")
    plot_confusion(y_te, best_pred, "True class vs. K-Means (UMAP-10) cluster, test set", "task6_confusion_umap_kmeans.png")  # fmt: skip

    # Choice of K (unsupervised criterion only) on UMAP-10 train embedding
    u_tr = umap_runs["euclidean"][0]
    ks = list(range(2, 16))
    sil = []
    for k in ks:
        lab = KMeans(k, n_init=5, random_state=SEED).fit_predict(u_tr)
        sil.append(silhouette_score(u_tr, lab, sample_size=SILHOUETTE_SAMPLE, random_state=SEED))
    fig, ax = new_figure("number of clusters K", "silhouette score", yunit="unitless",
                         title="K selection, K-Means on UMAP-10 (train)")  # fmt: skip
    ax.plot(ks, sil, marker="o")
    fig.savefig(FIGURES_DIR / "task6_silhouette_vs_k.png", bbox_inches="tight")
    Path(FIGURES_DIR / "task6_silhouette_vs_k.json").write_text(json.dumps(dict(zip(ks, sil, strict=True))))
    print("silhouette by K:", {k: round(s, 3) for k, s in zip(ks, sil, strict=True)})
    print("load time", f"{timer.times['load']:.1f}s")


if __name__ == "__main__":
    main()
