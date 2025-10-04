import argparse, re, random
from pathlib import Path
import pandas as pd

VALID_EXTS = {".avi", ".mp4", ".mov", ".mkv"}

label_re = re.compile(r"^V_([^_]+)_g(\d+)_c(\d+)$", re.IGNORECASE)

def parse_name(name: str):
    stem = Path(name).stem
    m = label_re.match(stem)
    if m:
        label = m.group(1)
        group = m.group(2)  # gXX -> treat as original video id
        return label, group
    # fallback if pattern differs
    if stem.startswith("V_"):
        stem = stem[2:]
    parts = stem.split("_")
    label = parts[0]
    group = parts[1] if len(parts) > 1 else stem
    return label, group

def build_rows(videos_dir: Path):
    files = [p for p in videos_dir.rglob("*") if p.suffix.lower() in VALID_EXTS]
    if not files:
        raise RuntimeError(f"No video files found in {videos_dir}")
    groups = {}
    for p in files:
        label, group = parse_name(p.name)
        key = (label, group)
        groups.setdefault(key, []).append(p)
    return groups

def split_groups(groups_for_label, train_ratio=0.7, val_ratio=0.15, seed=42):
    rnd = random.Random(seed)
    rnd.shuffle(groups_for_label)
    n = len(groups_for_label)
    n_train = max(1, round(train_ratio * n))
    n_val = max(1, round(val_ratio * n))
    if n_train + n_val > n:
        n_val = max(0, n - n_train)
    train_g = set(groups_for_label[:n_train])
    val_g   = set(groups_for_label[n_train:n_train+n_val])
    test_g  = set(groups_for_label[n_train+n_val:])
    return train_g, val_g, test_g

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir", required=True, help="Folder with videos (can be outside this project).")
    ap.add_argument("--out_csv", default="data/splits/labels.csv")
    ap.add_argument("--train", type=float, default=0.7)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--append", action="store_true", help="Append to existing CSV.")
    args = ap.parse_args()

    root = Path(args.videos_dir)
    all_groups = build_rows(root)  # {(label, group): [files]}
    # collect per-label group keys
    per_label = {}
    for (label, group), files in all_groups.items():
        per_label.setdefault(label, []).append((label, group))

    rows = []
    for label, group_keys in per_label.items():
        # unique group ids for this label
        uniq = sorted(set(group_keys))
        train_g, val_g, test_g = split_groups(uniq, args.train, args.val, args.seed)
        for (lbl, grp) in uniq:
            split = "train" if (lbl, grp) in train_g else ("val" if (lbl, grp) in val_g else "test")
            for p in all_groups[(lbl, grp)]:
                rows.append((p.as_posix(), lbl, split))

    df_new = pd.DataFrame(rows, columns=["video_path","label","split"])

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.append and out.exists():
        old = pd.read_csv(out)
        combined = pd.concat([old, df_new], ignore_index=True).drop_duplicates(subset=["video_path"])
        combined.to_csv(out, index=False)
        print(f"Appended {len(df_new)} rows → total {len(combined)}")
        print(combined.groupby(["label","split"]).size().unstack(fill_value=0))
    else:
        df_new.to_csv(out, index=False)
        print(f"Wrote {len(df_new)} rows → {out}")
        print(df_new.groupby(["label","split"]).size().unstack(fill_value=0))

if __name__ == "__main__":
    main()
