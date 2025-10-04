import argparse
import random
from pathlib import Path
import pandas as pd

def infer_label_from_name(name: str) -> str:
    # Examples: V_CricketShot_g01_c01.avi -> CricketShot
    #           V_PlayingCello_g02_c07.avi -> PlayingCello
    base = Path(name).stem
    if base.startswith("V_"):
        base = base[2:]
    return base.split("_")[0]

def split_indices(n: int, train_ratio=0.7, val_ratio=0.15, seed=42):
    idxs = list(range(n))
    random.Random(seed).shuffle(idxs)
    n_train = max(1, round(train_ratio * n))
    n_val = max(1, round(val_ratio * n))
    if n_train + n_val > n:
        n_val = max(0, n - n_train)
    n_test = max(0, n - n_train - n_val)
    return set(idxs[:n_train]), set(idxs[n_train:n_train+n_val]), set(idxs[n_train+n_val:])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos_dir", type=str, default="data/raw_videos", help="Root directory of videos")
    parser.add_argument("--out_csv", type=str, default="data/splits/labels.csv", help="Output CSV path")
    parser.add_argument("--train", type=float, default=0.7, help="Train ratio")
    parser.add_argument("--val", type=float, default=0.15, help="Validation ratio")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed")
    args = parser.parse_args()

    root = Path(args.videos_dir)
    if not root.exists():
        raise FileNotFoundError(f"Videos directory not found: {root}")

    exts = {".avi", ".mp4", ".mov", ".mkv"}
    files = [p for p in root.rglob("*") if p.suffix.lower() in exts]
    if not files:
        raise RuntimeError(f"No video files found under {root}")

    # Group by label
    by_label = {}
    for p in files:
        label = infer_label_from_name(p.name)
        by_label.setdefault(label, []).append(p)

    rows = []
    for label, paths in by_label.items():
        paths_sorted = sorted(paths, key=lambda x: x.name)
        n = len(paths_sorted)
        tr_idx, va_idx, te_idx = split_indices(n, args.train, args.val, args.seed)
        for i, p in enumerate(paths_sorted):
            if i in tr_idx:
                split = "train"
            elif i in va_idx:
                split = "val"
            else:
                split = "test"
            rel = p.relative_to(Path.cwd()) if p.is_absolute() else p
            # Force POSIX-style separators for cross-platform consistency
            rel_posix = rel.as_posix()
            rows.append((rel_posix, label, split))

    df = pd.DataFrame(rows, columns=["video_path", "label", "split"])
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(df.groupby(['label','split']).size().unstack(fill_value=0))

if __name__ == "__main__":
    main()
