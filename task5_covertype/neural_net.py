"""Task 5: neural network, a multilayer perceptron (MLP) in PyTorch.

    uv run python -m task5_covertype.neural_net

The same network is trained twice:
1. on the raw features;
2. on scaled features (numerical columns standardised, aspect as sin / cos).
Unlike a tree, a neural network computes weighted sums of its inputs: an
elevation around 3000 next to 0/1 columns makes training slow and unstable.

Early stopping on the validation set: training stops when the validation
accuracy has not improved for PATIENCE epochs, and the best weights are kept.
The whole dataset fits on the GPU, so batches are sliced there directly.
"""

import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import recall_score
from torch import nn

from common import set_seed, set_style
from task5_covertype.analysis import CLASS_NAMES, save
from task5_covertype.evaluate import evaluate
from task5_covertype.learning_dataset import encode_aspect, load_splits, scale_features

TAG = "neural_net"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HIDDEN = 256  # neurons per hidden layer
LAYERS = 2  # hidden layers
LEARNING_RATE = 1e-3
BATCH_SIZE = 1024
MAX_EPOCHS = 300
PATIENCE = 20  # epochs without progress on validation before stopping (the
# validation accuracy is noisy from one epoch to the next: 10 stopped too early)
# validation accuracy of the previous models, for the figure
REFERENCES = {"régression logistique": 0.727, "LightGBM": 0.964}


def to_tensor(X: pd.DataFrame) -> torch.Tensor:
    return torch.as_tensor(X.to_numpy(dtype=np.float32), device=DEVICE)


class TorchMLP:
    """MLP with the fit / predict interface of scikit-learn, so that it goes
    through evaluate.py like every other model. The validation set is given
    to the constructor, for early stopping."""

    def __init__(self, X_val: pd.DataFrame, y_val: pd.Series, seed: int = 0):
        self.X_val, self.y_val = X_val, y_val
        self.seed = seed
        self.history: list[dict] = []
        self.network: nn.Sequential | None = None
        # settings logged with the results; fit() adds the epochs actually run
        self.info = {"hidden": HIDDEN, "layers": LAYERS, "lr": LEARNING_RATE,
                     "batch_size": BATCH_SIZE, "patience": PATIENCE, "device": DEVICE.type}

    def build(self, n_features: int) -> nn.Sequential:
        layers, width = [], n_features
        for _ in range(LAYERS):
            layers += [nn.Linear(width, HIDDEN), nn.ReLU()]
            width = HIDDEN
        layers.append(nn.Linear(width, len(CLASS_NAMES)))
        return nn.Sequential(*layers).to(DEVICE)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TorchMLP":
        set_seed(self.seed)
        X_train, y_train = to_tensor(X), torch.as_tensor(y.to_numpy(dtype=np.int64), device=DEVICE)
        X_val, y_val = to_tensor(self.X_val), torch.as_tensor(self.y_val.to_numpy(dtype=np.int64),
                                                               device=DEVICE)
        self.network = self.build(X.shape[1])
        optimizer = torch.optim.Adam(self.network.parameters(), lr=LEARNING_RATE)
        loss_fn = nn.CrossEntropyLoss()

        best_accuracy, best_weights, waited = -1.0, None, 0
        for epoch in range(1, MAX_EPOCHS + 1):
            self.network.train()
            order = torch.randperm(len(y_train), device=DEVICE)
            total_loss = torch.zeros((), device=DEVICE)
            for start in range(0, len(order), BATCH_SIZE):
                batch = order[start:start + BATCH_SIZE]
                loss = loss_fn(self.network(X_train[batch]), y_train[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.detach() * len(batch)

            accuracy = (self._predict(X_val) == y_val).float().mean().item()
            self.history.append({"epoch": epoch,
                                 "train_loss": total_loss.item() / len(y_train),
                                 "val_accuracy": accuracy})
            if accuracy > best_accuracy:
                best_accuracy, waited = accuracy, 0
                best_weights = copy.deepcopy(self.network.state_dict())
            else:
                waited += 1
                if waited >= PATIENCE:
                    break
        self.network.load_state_dict(best_weights)
        self.best_epoch = int(np.argmax([h["val_accuracy"] for h in self.history])) + 1
        self.info.update(best_epoch=self.best_epoch, epochs_run=len(self.history))
        return self

    @torch.no_grad()
    def _predict(self, X: torch.Tensor) -> torch.Tensor:
        self.network.eval()
        return self.network(X).argmax(dim=1)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._predict(to_tensor(X)).cpu().numpy()

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.network.parameters())

    def __getstate__(self) -> dict:
        """What is saved (and measured by model_size_mb): the weights only,
        not the validation set kept for early stopping."""
        return {"state_dict": {k: v.cpu() for k, v in self.network.state_dict().items()}}


def plot_histories(histories: dict[str, pd.DataFrame]) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.5))
    for (name, history), color in zip(histories.items(), ("C3", "C0"), strict=True):
        left.plot(history["epoch"], history["train_loss"], color=color, label=name)
        right.plot(history["epoch"], history["val_accuracy"], color=color, label=name)
    left.set_yscale("log")
    left.set_xlabel("époque (un passage sur les 406 708 parcelles d'entraînement)")
    left.set_ylabel("perte d'entropie croisée sur l'entraînement (échelle log)")
    left.set_title("Perte d'entraînement")
    left.legend()

    for (name, score), style in zip(REFERENCES.items(), (":", "-."), strict=True):
        right.axhline(score, color="black", linestyle=style, linewidth=1, label=name)
    right.set_xlabel("époque")
    right.set_ylabel("accuracy sur la validation")
    right.set_title("MLP : effet de la mise à l'échelle")
    right.set_ylim(0.70, 1.0)
    right.legend(loc="lower right")
    save(fig, "neural_net_curves")


def main() -> None:
    set_style()
    print(f"device: {DEVICE}")
    splits = load_splits()
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_train_scaled, X_val_scaled = scale_features(encode_aspect(X_train),
                                                  encode_aspect(X_val))

    variants = {
        "données brutes": (X_train, X_val),
        "mise à l'échelle + sin/cos": (X_train_scaled, X_val_scaled),
    }
    histories = {}
    for label, (Xt, Xv) in variants.items():
        model = TorchMLP(Xv, y_val)
        # model.info is filled during fit, before evaluate() logs it
        result = evaluate(f"MLP, {label}", model, Xt, y_train, Xv, y_val, tag=TAG,
                          config=model.info)
        histories[label] = pd.DataFrame(model.history)

        print(f"\n{result['name']}: accuracy {result['accuracy']:.4f}, "
              f"F1 macro {result['f1_macro']:.4f}, fit {result['fit_seconds']:.1f} s, "
              f"predict {result['predict_seconds']:.3f} s, {result['size_mb']:.2f} MB, "
              f"{model.n_parameters()} parameters, best epoch {model.best_epoch} "
              f"of {len(model.history)}")
        recalls = recall_score(y_val, result["predictions"], average=None)
        print("recall per class:", ", ".join(
            f"{name} {r:.2f}" for name, r in zip(CLASS_NAMES, recalls, strict=True)))

    plot_histories(histories)


if __name__ == "__main__":
    main()
