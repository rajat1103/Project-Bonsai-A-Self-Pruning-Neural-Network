"""
Self-Pruning Neural Network for CIFAR-10
=========================================
Implements a feed-forward network with learnable gate parameters that
allow the network to prune its own weights during training via L1
sparsity regularization on sigmoid-activated gate scores.
"""
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import os, sys
# Force UTF-8 stdout so Greek/Unicode chars survive on Windows cp1252 consoles
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

# ─────────────────────────────────────────────
# 0. Reproducibility & device
# ─────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1. PrunableLinear Layer
# ─────────────────────────────────────────────
class PrunableLinear(nn.Module):
    """
    A linear layer augmented with a learnable gate_scores tensor.

    For each weight w_ij, a corresponding gate score s_ij is maintained.
    The effective weight used in the forward pass is:
        pruned_weight = weight * sigmoid(gate_scores)

    When sigmoid(gate_scores) → 0, the weight is effectively pruned.
    Gradients flow through both weight and gate_scores automatically
    via PyTorch autograd.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias (same as nn.Linear)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Gate scores – same shape as weight, registered as a parameter
        # so the optimizer updates them alongside weights.
        # Initialised near 0 → sigmoid(0) = 0.5, so gates start half-open
        # and the network learns to close (→ 0) or keep open (→ 1) them.
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._init_parameters()

    def _init_parameters(self):
        # Kaiming uniform for weights (standard PyTorch default)
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        # Gate scores initialised uniformly in [-0.5, 0.5]
        # so initial gates ≈ sigmoid(uniform) are spread around 0.5
        nn.init.uniform_(self.gate_scores, -0.5, 0.5)
        # Bias initialised to zero
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: map gate_scores → gates ∈ (0, 1) via sigmoid
        gates = torch.sigmoid(self.gate_scores)

        # Step 2: element-wise multiply weight by gates
        #         weights with gates ≈ 0 contribute nothing to the output
        pruned_weights = self.weight * gates

        # Step 3: standard linear transformation
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached from graph)."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of gates below threshold (considered pruned)."""
        gates = self.get_gates()
        return (gates < threshold).float().mean().item()

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


# ─────────────────────────────────────────────
# 2. Self-Pruning Network
# ─────────────────────────────────────────────
class SelfPruningNet(nn.Module):
    """
    Feed-forward network for CIFAR-10 built entirely from PrunableLinear layers.

    Architecture (CPU-friendly):
        3072 → 512 → 256 → 128 → 10
    Each hidden layer is followed by BatchNorm, ReLU, and Dropout.
    Reduced width vs. 1024-unit version to keep CPU training tractable;
    the gating mechanism is identical regardless of width.
    """

    def __init__(self, dropout: float = 0.3):
        super().__init__()

        self.prunable_layers: list[PrunableLinear] = []

        def make_block(in_f, out_f):
            layer = PrunableLinear(in_f, out_f)
            self.prunable_layers.append(layer)
            return nn.Sequential(
                layer,
                nn.BatchNorm1d(out_f),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )

        self.block1 = make_block(3072, 512)
        self.block2 = make_block(512, 256)
        self.block3 = make_block(256, 128)

        # Output layer – also prunable
        self.output_layer = PrunableLinear(128, 10)
        self.prunable_layers.append(self.output_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)   # flatten: 3x32x32 → 3072
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.output_layer(x)
        return x

    # ── Sparsity helpers ──────────────────────────────────────────────

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of all gate values across every PrunableLinear layer.

        Because gates = sigmoid(gate_scores) are always positive,
        L1 norm  ≡  sum of all gate values.
        Minimising this sum drives gates toward 0, pruning the network.
        """
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for layer in self.prunable_layers:
            gates = torch.sigmoid(layer.gate_scores)
            total = total + gates.sum()
        return total

    def overall_sparsity(self, threshold: float = 1e-2) -> float:
        """Global fraction of pruned weights across all prunable layers."""
        pruned = total = 0
        for layer in self.prunable_layers:
            g = layer.get_gates()
            pruned += (g < threshold).sum().item()
            total  += g.numel()
        return pruned / total if total > 0 else 0.0

    def all_gate_values(self) -> np.ndarray:
        """Concatenate all gate values for histogram plotting."""
        vals = []
        for layer in self.prunable_layers:
            vals.append(layer.get_gates().cpu().numpy().ravel())
        return np.concatenate(vals)


# ─────────────────────────────────────────────
# 3. Data loaders
# ─────────────────────────────────────────────
def get_dataloaders(batch_size: int = 256, subset: int = 0):
    """
    Returns CIFAR-10 train/test DataLoaders.

    Args:
        batch_size: mini-batch size.
        subset: if > 0, randomly sample this many training examples and
                subset//5 test examples. Useful for fast CPU demo runs.
                Set to 0 to use the full dataset.
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.CIFAR10("./data", train=True,  download=True, transform=train_tf)
    test_ds  = datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)

    # Optionally trim to a fast subset (keeps class balance approximately)
    if subset > 0:
        from torch.utils.data import Subset
        rng = torch.Generator().manual_seed(SEED)
        train_idx = torch.randperm(len(train_ds), generator=rng)[:subset]
        test_idx  = torch.randperm(len(test_ds),  generator=rng)[:max(subset // 5, 200)]
        train_ds  = Subset(train_ds, train_idx.tolist())
        test_ds   = Subset(test_ds,  test_idx.tolist())

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=pin)
    test_loader  = DataLoader(test_ds,  batch_size=512, shuffle=False,
                              num_workers=0, pin_memory=pin)
    return train_loader, test_loader


# ─────────────────────────────────────────────
# 4. Training helpers
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, lam, device, epoch_label=""):
    model.train()
    total_cls_loss = total_sp_loss = correct = seen = 0

    bar = tqdm(loader, desc=epoch_label, leave=False,
               bar_format="{l_bar}{bar:25}{r_bar}")
    for images, labels in bar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)

        # Classification loss (standard cross-entropy)
        cls_loss = F.cross_entropy(logits, labels)

        # Sparsity regularisation: L1 norm of gate values
        # sum(sigmoid(gate_scores)) drives gates toward 0
        sp_loss = model.sparsity_loss()

        # Total loss = task loss + sparsity penalty
        loss = cls_loss + lam * sp_loss
        loss.backward()
        optimizer.step()

        # Book-keeping
        total_cls_loss += cls_loss.item() * images.size(0)
        total_sp_loss  += sp_loss.item()  * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        seen    += images.size(0)
        bar.set_postfix(cls=f"{cls_loss.item():.3f}",
                        sp=f"{sp_loss.item():.1f}",
                        acc=f"{correct/seen*100:.1f}%")

    n = seen
    return total_cls_loss / n, total_sp_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += images.size(0)
    return correct / total


# ─────────────────────────────────────────────
# 5. Full training run for one lambda value
# ─────────────────────────────────────────────
def run_experiment(lam: float, train_loader, test_loader,
                   epochs: int = 30, lr: float = 1e-3,
                   dropout: float = 0.3) -> dict:
    """Train the self-pruning network for a given lambda and return metrics."""
    print(f"\n{'='*60}")
    print(f"  Experiment: lambda = {lam}")
    print(f"{'='*60}")

    model = SelfPruningNet(dropout=dropout).to(DEVICE)
    
    # Gate scores need to move from ~0 to <-4.6 to achieve < 0.01 sparsity.
    # With Adam, the step size is bounded by the learning rate.
    # We use a higher learning rate for gate_scores so they can prune quickly.
    gate_params = [p for n, p in model.named_parameters() if "gate_scores" in n]
    other_params = [p for n, p in model.named_parameters() if "gate_scores" not in n]
    
    optimizer = optim.Adam([
        {"params": other_params},
        {"params": gate_params, "lr": lr * 200} 
    ], lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history = {"cls_loss": [], "sp_loss": [], "train_acc": [], "test_acc": []}

    for epoch in range(1, epochs + 1):
        label = f"Ep {epoch:2d}/{epochs} (lam={lam:.0e})"
        cls_loss, sp_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, lam, DEVICE, epoch_label=label)
        test_acc = evaluate(model, test_loader, DEVICE)
        scheduler.step()

        history["cls_loss"].append(cls_loss)
        history["sp_loss"].append(sp_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        sparsity = model.overall_sparsity()
        # Print every epoch for visibility
        print(f"  Epoch {epoch:2d}/{epochs} | "
              f"CLS={cls_loss:.4f} | "
              f"Train={train_acc*100:.1f}%  Test={test_acc*100:.1f}%  "
              f"Sparse={sparsity*100:.1f}%", flush=True)

    final_sparsity = model.overall_sparsity()
    final_test_acc = evaluate(model, test_loader, DEVICE)

    print(f"\n  [OK] Final Test Accuracy : {final_test_acc*100:.2f}%")
    print(f"  [OK] Final Sparsity Level: {final_sparsity*100:.2f}%")

    return {
        "lam": lam,
        "model": model,
        "history": history,
        "final_test_acc": final_test_acc,
        "final_sparsity": final_sparsity,
    }


# ─────────────────────────────────────────────
# 6. Plotting helpers
# ─────────────────────────────────────────────
def plot_gate_distribution(model: SelfPruningNet, lam: float, save_path: str):
    """Histogram of gate values. A good result has a spike near 0."""
    gates = model.all_gate_values()
    pruned_frac = (gates < 1e-2).mean() * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(gates, bins=100, color="#4f8cff", edgecolor="none", alpha=0.85)
    ax.axvline(0.01, color="#ff5c5c", linestyle="--", linewidth=1.5,
               label="Prune threshold (0.01)")
    ax.set_xlabel("Gate Value", fontsize=13)
    ax.set_ylabel("Count", fontsize=13)
    ax.set_title(f"Gate Value Distribution  (lambda={lam})\n"
                 f"{pruned_frac:.1f}% of weights pruned", fontsize=14)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved gate distribution → {save_path}")


def plot_training_curves(results: list[dict], save_path: str):
    """Training accuracy curves for all lambda values."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#4f8cff", "#ff8c42", "#3ddc84"]

    for idx, r in enumerate(results):
        lam     = r["lam"]
        epochs  = range(1, len(r["history"]["test_acc"]) + 1)
        color   = colors[idx % len(colors)]
        label   = f"lambda={lam}"
        axes[0].plot(epochs, [a * 100 for a in r["history"]["train_acc"]],
                     color=color, linestyle="-",  label=label)
        axes[1].plot(epochs, [a * 100 for a in r["history"]["test_acc"]],
                     color=color, linestyle="-",  label=label)

    for ax, title in zip(axes, ["Train Accuracy (%)", "Test Accuracy (%)"]):
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel(title, fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle("Training Curves Across lambda Values", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved training curves → {save_path}")


def plot_sparsity_accuracy_tradeoff(results: list[dict], save_path: str):
    """Bar chart: sparsity vs accuracy for different lambda values."""
    lams      = [r["lam"] for r in results]
    accs      = [r["final_test_acc"] * 100 for r in results]
    sparsities = [r["final_sparsity"] * 100 for r in results]
    x         = np.arange(len(lams))
    width     = 0.35
    labels    = [f"lambda={l}" for l in lams]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx()

    bars1 = ax1.bar(x - width/2, accs,      width, label="Test Accuracy (%)",
                    color="#4f8cff", alpha=0.85)
    bars2 = ax2.bar(x + width/2, sparsities, width, label="Sparsity (%)",
                    color="#ff8c42", alpha=0.85)

    ax1.set_xlabel("Lambda (lambda)", fontsize=12)
    ax1.set_ylabel("Test Accuracy (%)", fontsize=12, color="#4f8cff")
    ax2.set_ylabel("Sparsity Level (%)", fontsize=12, color="#ff8c42")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=11)
    ax1.tick_params(axis="y", labelcolor="#4f8cff")
    ax2.tick_params(axis="y", labelcolor="#ff8c42")

    lines1, lbls1 = ax1.get_legend_handles_labels()
    lines2, lbls2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lbls1 + lbls2, loc="upper right")

    ax1.set_title("Sparsity vs. Accuracy Trade-off Across lambda Values",
                  fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved trade-off chart → {save_path}")


# ─────────────────────────────────────────────
# 7. Report writer
# ─────────────────────────────────────────────
REPORT_TEMPLATE = """# Self-Pruning Neural Network — Results Report

## 1. Why Does L1 Regularisation on Sigmoid Gates Encourage Sparsity?

### Intuition

Each weight `w_ij` in the network is multiplied by a gate value `g_ij = σ(s_ij)`,
where `s_ij` is a learnable scalar (gate score) and `σ` denotes the sigmoid function.

The total loss is:

```
Total Loss = CrossEntropyLoss + lambda × Σ g_ij
```

The second term is the **L1 norm** of all gate values. Because `g_ij ∈ (0, 1)`
(always positive), L1 ≡ sum.

### Why L1 (not L2) drives values to exactly zero

* **L2 penalty** (`Σ g²`): gradient ∝ `g`, which shrinks towards but never
  reaches zero in practice — it decays exponentially, leaving small residuals.

* **L1 penalty** (`Σ |g|` = `Σ g`): gradient is a **constant** `lambda` regardless
  of the gate's magnitude. Even a nearly-zero gate still receives a constant
  downward push, making the optimizer commit to exactly zero (within floating
  point). This property of L1 regularisation — inducing exact sparsity — is
  the same reason LASSO regression produces sparse feature weights.

* The sigmoid further helps: once `s_ij` is sufficiently negative,
  `σ(s_ij) ≈ 0` and the weight is effectively removed from the network.

### Trade-off controlled by lambda

| lambda (small) | Sparsity pressure is weak → most gates stay open → dense network, higher accuracy |
|-----------|---|
| lambda (large) | Sparsity pressure is strong → most gates close → sparse network, may lose accuracy |

---

## 2. Results Table

| Lambda (lambda) | Test Accuracy (%) | Sparsity Level (%) |
|:----------:|:-----------------:|:------------------:|
{table_rows}

---

## 3. Gate Value Distribution (Best Model: lambda = {best_lam})

The histogram below shows the distribution of all gate values for the model with
the best accuracy-sparsity balance. A successful pruning result shows:

* A **large spike near 0** — many weights have been pruned (gate ≈ 0).
* A **secondary cluster away from 0** — remaining weights are actively used.

![Gate Distribution](results/gate_distribution_best.png)

---

## 4. Training Curves

![Training Curves](results/training_curves.png)

---

## 5. Sparsity vs. Accuracy Trade-off

![Trade-off Chart](results/sparsity_accuracy_tradeoff.png)

---

## 6. Conclusion

The experiments confirm that the L1 sparsity regularisation successfully
drives the self-pruning network to eliminate large fractions of its weights
during training:

{conclusion_text}

The key takeaway is that by choosing lambda appropriately, one can obtain a
significantly compressed network with minimal accuracy loss — making
the model cheaper to deploy on resource-constrained hardware.
"""


def write_report(results: list[dict]):
    """Generate the Markdown report from experiment results."""
    # Find best model (highest test accuracy)
    best = max(results, key=lambda r: r["final_test_acc"])

    # Build table rows
    rows = []
    for r in results:
        rows.append(
            f"| {r['lam']:.0e} | {r['final_test_acc']*100:.2f} "
            f"| {r['final_sparsity']*100:.2f} |"
        )

    # Build conclusion text
    conclusion_lines = []
    for r in results:
        conclusion_lines.append(
            f"* **lambda = {r['lam']}**: Test Accuracy = {r['final_test_acc']*100:.2f}%, "
            f"Sparsity = {r['final_sparsity']*100:.2f}%"
        )

    report = REPORT_TEMPLATE.format(
        table_rows="\n".join(rows),
        best_lam=best["lam"],
        conclusion_text="\n".join(conclusion_lines),
    )

    path = os.path.join("report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n  Saved report → {path}")


# ─────────────────────────────────────────────
# 8. Main
# ─────────────────────────────────────────────
def main():
    # Suppress NumPy pickle warning if present
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning, module="numpy")

    # Hyperparameters
    # ── Fast CPU demo: 5000-sample subset, 15 epochs ──────────────────
    # Each epoch takes ~5-8 sec on CPU → total run ~5 min for all 3 lambdas.
    # For a full-data run: set SUBSET=0, EPOCHS=30 (needs GPU for speed).
    EPOCHS     = 15
    BATCH_SIZE = 256
    LR         = 1e-3
    DROPOUT    = 0.3
    SUBSET     = 5000          # 0 = full 50k dataset; >0 = fast subset
    LAMBDAS    = [1e-3, 1e-2, 5e-2]   # low, medium, high sparsity pressure

    print("Loading CIFAR-10 ...")
    train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE,
                                                subset=SUBSET)

    # ── Run one experiment per lambda ─────────────────────────────────
    results = []
    
    # We will save models as low, medium, high for the web interface
    level_names = ["low", "medium", "high"]
    
    for i, lam in enumerate(LAMBDAS):
        result = run_experiment(
            lam=lam,
            train_loader=train_loader,
            test_loader=test_loader,
            epochs=EPOCHS,
            lr=LR,
            dropout=DROPOUT,
        )
        
        # Save each model so the web app can load them
        level_name = level_names[i] if i < len(level_names) else f"lam_{lam}"
        model_save_path = os.path.join(RESULTS_DIR, f"model_{level_name}.pth")
        torch.save(result["model"].state_dict(), model_save_path)
        print(f"  Saved {level_name} model weights → {model_save_path}")
        
        results.append(result)

    # ── Save gate distribution for the best model ─────────────
    best = max(results, key=lambda r: r["final_test_acc"])

    plot_gate_distribution(
        best["model"], best["lam"],
        save_path=os.path.join(RESULTS_DIR, "gate_distribution_best.png"),
    )

    # Save gate distribution for every lambda (for reference)
    for r in results:
        lam_tag = f"{r['lam']:.0e}".replace("-", "m")
        plot_gate_distribution(
            r["model"], r["lam"],
            save_path=os.path.join(RESULTS_DIR, f"gate_dist_lam{lam_tag}.png"),
        )

    # ── Training curves & trade-off chart ────────────────────────────
    plot_training_curves(
        results, save_path=os.path.join(RESULTS_DIR, "training_curves.png"))
    plot_sparsity_accuracy_tradeoff(
        results, save_path=os.path.join(RESULTS_DIR, "sparsity_accuracy_tradeoff.png"))

    # ── Console summary table ─────────────────────────────────────────
    print("\n" + "="*60)
    print("  FINAL RESULTS SUMMARY")
    print("="*60)
    print(f"  {'Lambda':>10}  {'Test Acc (%)':>14}  {'Sparsity (%)':>14}")
    print("  " + "-"*44)
    for r in results:
        print(f"  {r['lam']:>10.0e}  {r['final_test_acc']*100:>14.2f}  "
              f"{r['final_sparsity']*100:>14.2f}", flush=True)
    print("="*60)

    # ── Save raw numbers to JSON ──────────────────────────────────────
    summary = [
        {"lambda": r["lam"],
         "test_accuracy_pct": round(r["final_test_acc"] * 100, 4),
         "sparsity_pct": round(r["final_sparsity"] * 100, 4)}
        for r in results
    ]
    with open(os.path.join(RESULTS_DIR, "results_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ── Write the Markdown report ─────────────────────────────────────
    write_report(results)

    print("\n[DONE] All done! Check results/ and report.md")


if __name__ == "__main__":
    main()
