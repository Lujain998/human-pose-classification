import argparse, json, torch, numpy as np
from pathlib import Path
from models.lstm import PoseLSTM
from build_sequences import root_center_scale, slice_windows
import numpy as np

def load_npy_pose(npy_path: str):
    arr = np.load(npy_path)  # [T,33,4]
    xyz = root_center_scale(arr)  # [T,33,3]
    wins = slice_windows(xyz, seq_len=96, stride=96)
    if not wins:
        raise RuntimeError("Sequence too short.")
    x = wins[0].astype(np.float32)  # [L,D]
    return x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="models/best_lstm.pt")
    ap.add_argument("--npy_pose", type=str, required=True, help="Path to a .npy pose file (from MediaPipe extraction).")
    ap.add_argument("--labels_json", type=str, default="data/poses_mediapipe/dataset.labels.json")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = PoseLSTM(d_in=ckpt["d_in"], hidden_size=ckpt["hidden_size"],
                     num_layers=ckpt["num_layers"], n_classes=ckpt["n_classes"],
                     dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["model"])
    model.eval()

    x = load_npy_pose(args.npy_pose)  # [L,D]
    x = torch.from_numpy((x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-6)).unsqueeze(0)

    with open(args.labels_json, "r", encoding="utf-8") as f:
        id2label = {int(k): v for k, v in json.load(f).items()}

    with torch.no_grad():
        logits = model(x)
        pred = torch.argmax(logits, dim=1).item()
        print("Predicted:", id2label[pred])

if __name__ == "__main__":
    main()
