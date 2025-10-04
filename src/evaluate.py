import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from src.models.lstm import PoseLSTM
from src.models.transformer import PoseTransformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--labels_json", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--batch_size", type=int, default=64)

    ap.add_argument("--model", type=str, default="lstm", choices=["lstm", "transformer"])
    ap.add_argument("--hidden_size", type=int, default=384)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)

    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--tf_layers", type=int, default=2)
    ap.add_argument("--ff", type=int, default=512)

    ap.add_argument("--norm", type=str, default=None, help="Path to saved normalization stats (*.npz)")
    ap.add_argument("--Seed", type=int, default=0, help="random seed for reproducibility")

    args = ap.parse_args()

    # --------------- Set random seed for reproducibility ---------------
    torch.manual_seed(args.Seed)
    np.random.seed(args.Seed)
    random.seed(args.Seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.Seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">> Using device: {device}")

    # --------------- Load dataset ---------------
    data = np.load(args.dataset, allow_pickle=True)
    X, y, splits = data["X"], data["y"], data["splits"]

    # load normalization stats if provided
    if args.norm and Path(args.norm).exists():
        ns = np.load(args.norm)
        mean, std = ns["mean"], ns["std"]
        X = (X - mean) / std

    # --------------- Load labels mapping ---------------
    with open(args.labels_json, "r", encoding="utf-8") as f:
        labels_raw = json.load(f)

    # Supports both {"CricketShot": 0, "PlayingCello": 1, ...} and {"0": "CricketShot", ...}
    if all(isinstance(k, str) and not k.isdigit() for k in labels_raw.keys()):
        id2label = {int(v): k for k, v in labels_raw.items()}
    else:
        id2label = {int(k): v for k, v in labels_raw.items()}

    n_classes = len(id2label)
    d_in = X.shape[2]

    # --------------- Select split ---------------
    if isinstance(splits[0], str):
        idx = np.where(splits == args.split)[0]
    else:
        idx = splits.item()[args.split]

    X_sel = torch.from_numpy(X[idx]).float()
    y_sel = torch.from_numpy(y[idx]).long()
    dl = DataLoader(TensorDataset(X_sel, y_sel), batch_size=args.batch_size, shuffle=False)

    # --------------- Build model ---------------
    if args.model == "lstm":
        model = PoseLSTM(
            d_in=d_in,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            n_classes=n_classes,
            dropout=args.dropout,
        )
    else:
        model = PoseTransformer(
            input_size=d_in,
            num_classes=n_classes,
            d_model=args.d_model,
            nhead=args.nhead,
            tf_layers=args.tf_layers,
            ff=args.ff,
            dropout=args.dropout,
        )

    # --------------- Load checkpoint ---------------
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()

    # --------------- Evaluation ---------------
    all_y, all_p = [], []
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(device)
            logits = model(xb)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_p.append(preds)
            all_y.append(yb.numpy())

    y_true = np.concatenate(all_y)
    y_pred = np.concatenate(all_p)

    # --------------- Metrics ---------------
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Macro-F1:", f1_score(y_true, y_pred, average="macro"))
    names = [id2label[i] for i in range(len(id2label))]
    print("\nClassification report:\n")
    print(classification_report(y_true, y_pred, target_names=names))
    print("\nConfusion matrix:\n")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()
