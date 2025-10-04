import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.utils.class_weight import compute_class_weight

from src.models import PoseLSTM, PoseTransformer
from src.utils import train_epoch, eval_epoch


# ---------- Focal Loss (يدعم alpha واختياريًا class weight) ----------
class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None,
                 alpha: torch.Tensor | None = None, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.weight = weight      # class weights (من sklearn) إن وجدت
        self.alpha = alpha        # أوزان alpha لكل فئة إن وُجدت
        self.reduction = reduction

    def forward(self, logits, targets):
        # CE per-sample
        ce = nn.functional.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        loss = (1 - pt) ** self.gamma * ce

        # لو فيه alpha، نضرب كل عينة بـ alpha[class]
        if self.alpha is not None:
            loss = loss * self.alpha[targets]

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def main():
    # ---------------- Args ----------------
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--labels_json", type=str, required=True)

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.5)

    parser.add_argument("--model", type=str, choices=["lstm", "transformer"], default="transformer")
    # Transformer
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--tf_layers", type=int, default=2)
    parser.add_argument("--ff", type=int, default=512)

    # Loss options
    parser.add_argument("--loss", type=str, choices=["ce", "focal"], default="ce")
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--focal_alpha", type=float, nargs="*", default=None,
                        help="قائمة alpha لكل فئة بطول num_classes (مثال: 1 1 1 2.5 1)")

    # Imbalance handling
    parser.add_argument("--oversample", action="store_true")
    parser.add_argument("--class_weights", action="store_true")

    # Training niceties
    parser.add_argument("--save_dir", type=str, default="./models")
    parser.add_argument("--patience", type=int, default=10, help="إيقاف مبكر بعد عدم تحسن هذا العدد من العصور")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="قصّ التدرج")
    parser.add_argument("--Seed", type=int, default=0, help="random seed for reproducibility")

    args = parser.parse_args()
    os.environ["PYTHONHASHSEED"] = str(args.Seed)
    # حتى لو على CPU، ضبط هذه القيم آمن:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # --------------- Set random seed for reproducibility ---------------
    import random
    torch.manual_seed(args.Seed)
    np.random.seed(args.Seed)
    random.seed(args.Seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.Seed)

    os.makedirs(args.save_dir, exist_ok=True)

    args = parser.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">> Using device: {device}")

    # --------------- Load dataset ---------------
    data = np.load(args.dataset, allow_pickle=True)
    X, y, splits = data["X"], data["y"], data["splits"]

    # splits قد تكون مصفوفة سلاسل ('train','val','test') أو dict indices
    if isinstance(splits[0], str):
        train_idx = np.where(splits == "train")[0]
        val_idx   = np.where(splits == "val")[0]
        test_idx  = np.where(splits == "test")[0]
    else:
        sp = splits.item()
        train_idx, val_idx, test_idx = sp["train"], sp["val"], sp["test"]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val,   y_val   = X[val_idx],   y[val_idx]
    X_test,  y_test  = X[test_idx],  y[test_idx]

    # --------------- Tensors / Datasets / Loaders ---------------
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t   = torch.tensor(X_val,   dtype=torch.float32)
    y_val_t   = torch.tensor(y_val,   dtype=torch.long)
    X_test_t  = torch.tensor(X_test,  dtype=torch.float32)
    y_test_t  = torch.tensor(y_test,  dtype=torch.long)

    train_ds = TensorDataset(X_train_t, y_train_t)
    val_ds   = TensorDataset(X_val_t,   y_val_t)
    test_ds  = TensorDataset(X_test_t,  y_test_t)

    num_classes = int(len(np.unique(y)))

    if args.oversample:
        y_np = y_train.astype(int)
        class_counts = np.bincount(y_np, minlength=num_classes).astype(float)
        class_counts[class_counts == 0] = 1.0
        sample_weights = 1.0 / class_counts[y_np]

        gen = torch.Generator()
        gen.manual_seed(args.Seed)  # ← تثبيت مولّد السحب للـoversampling

        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
            generator=gen,   # ← مهم لثبات السامبلر
    )
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    else:
       train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    val_loader  = DataLoader(val_ds,  batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    # --------------- Build model ---------------
    d_in = X.shape[2]
    if args.model == "transformer":
        model = PoseTransformer(
            input_size=d_in,
            d_model=args.d_model,
            nhead=args.nhead,
            tf_layers=args.tf_layers,
            ff=args.ff,
            dropout=args.dropout,
            num_classes=num_classes
        )
    else:
        model = PoseLSTM(
            input_size=d_in,
            hidden_size=args.d_model,
            num_layers=args.tf_layers,
            num_classes=num_classes,
            dropout=args.dropout
        )
    model = model.to(device)

    # --------------- Loss ---------------
    class_weights_t = None
    if args.class_weights:
        cw = compute_class_weight(class_weight="balanced", classes=np.unique(y), y=y)
        class_weights_t = torch.tensor(cw, dtype=torch.float32, device=device)
        print(">> Using class weights:", class_weights_t.detach().cpu().numpy())

    if args.loss == "ce":
        criterion = nn.CrossEntropyLoss(weight=class_weights_t)
    else:
        alpha_t = None
        if args.focal_alpha is not None and len(args.focal_alpha) > 0:
            if len(args.focal_alpha) != num_classes:
                raise ValueError(f"--focal_alpha length {len(args.focal_alpha)} != num_classes {num_classes}")
            alpha_t = torch.tensor(args.focal_alpha, dtype=torch.float32, device=device)
        criterion = FocalLoss(gamma=args.focal_gamma, weight=class_weights_t, alpha=alpha_t).to(device)

    # --------------- Optimizer ---------------
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # --------------- Train with early stopping ---------------
    best_f1 = 0.0
    epochs_no_improve = 0
    best_path = os.path.join(args.save_dir, f"best_{args.model}.pt")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, args.max_grad_norm)
        val_loss, val_acc, val_f1, _ = eval_epoch(model, val_loader, criterion)

        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), best_path)
            print(f"  -> saved {best_path}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print("Early stopping.")
                break

    print(f"Best val F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
