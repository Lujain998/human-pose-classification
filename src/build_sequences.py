import os, argparse, json
import numpy as np, pandas as pd
from pathlib import Path
from tqdm import tqdm


def compute_handface_features(seq_xyz):
    NOSE, LW, RW = 0, 15, 16
    nose = seq_xyz[:, NOSE, :2]
    lw   = seq_xyz[:, LW,   :2]
    rw   = seq_xyz[:, RW,   :2]
    d_l = np.linalg.norm(lw - nose, axis=1, keepdims=True)
    d_r = np.linalg.norm(rw - nose, axis=1, keepdims=True)
    vd_l = np.diff(d_l, axis=0, prepend=d_l[:1])
    vd_r = np.diff(d_r, axis=0, prepend=d_r[:1])
    vec_l = lw - nose
    vec_r = rw - nose
    ang_l = np.arctan2(vec_l[:,1], vec_l[:,0]).reshape(-1,1)
    ang_r = np.arctan2(vec_r[:,1], vec_r[:,0]).reshape(-1,1)
    hf = np.concatenate([d_l, d_r, vd_l, vd_r, ang_l, ang_r], axis=1)
    hf_tiled = np.repeat(hf[:, None, :], seq_xyz.shape[1], axis=1)
    return hf_tiled


def compute_swing_features(seq_xyz):
    L_SH, R_SH = 11, 12
    L_W,  R_W  = 15, 16
    lw = seq_xyz[:, L_W, :]
    rw = seq_xyz[:, R_W, :]
    lsh = seq_xyz[:, L_SH, :]
    rsh = seq_xyz[:, R_SH, :]
    dx_lr = (rw[:, 0] - lw[:, 0]).reshape(-1, 1)
    ddx_lr = np.diff(dx_lr, axis=0, prepend=dx_lr[:1])
    vl = np.diff(lw, axis=0, prepend=lw[:1])
    vr = np.diff(rw, axis=0, prepend=rw[:1])
    speed_l = np.linalg.norm(vl, axis=1, keepdims=True)
    speed_r = np.linalg.norm(vr, axis=1, keepdims=True)
    sh_vec = rsh[:, :2] - lsh[:, :2]
    sh_angle = np.arctan2(sh_vec[:, 1], sh_vec[:, 0]).reshape(-1, 1)
    d_sh_angle = np.diff(sh_angle, axis=0, prepend=sh_angle[:1])
    swing = np.concatenate([dx_lr, ddx_lr, speed_l, speed_r, sh_angle, d_sh_angle], axis=1)
    swing_tiled = np.repeat(swing[:, None, :], seq_xyz.shape[1], axis=1)
    return swing_tiled


def _xyz_only(arr):
    return arr[..., :3]

def root_center_scale(seq):
    root = (seq[:,23,:3] + seq[:,24,:3]) / 2.0
    xyz = seq[:,:,:3] - root[:,None,:]
    hip_dist = np.linalg.norm(seq[:,23,:3] - seq[:,24,:3], axis=1)
    s = np.median(hip_dist[hip_dist>1e-6]) if np.any(hip_dist>1e-6) else 1.0
    xyz /= max(s, 1e-6)
    return xyz

def add_velocity(xyz):
    vel = np.diff(xyz, axis=0, prepend=xyz[:1])
    return np.concatenate([xyz, vel], axis=2)

def angle_cos(a, b, c):
    a, b, c = _xyz_only(a), _xyz_only(b), _xyz_only(c)
    ba = a - b
    bc = c - b
    nba = ba / (np.linalg.norm(ba, axis=-1, keepdims=True) + 1e-6)
    nbc = bc / (np.linalg.norm(bc, axis=-1, keepdims=True) + 1e-6)
    return (nba * nbc).sum(axis=-1, keepdims=True)

def add_joint_angles(xyz_like):
    pairs = [
        (11,13,15), (12,14,16),
        (23,25,27), (24,26,28),
        (23,11,13), (24,12,14),
    ]
    feats = []
    for a,b,c in pairs:
        feats.append(angle_cos(xyz_like[:,a,:], xyz_like[:,b,:], xyz_like[:,c,:]))
    ang = np.concatenate(feats, axis=1)
    ang_tiled = np.repeat(ang[:,None,:], xyz_like.shape[1], axis=1)
    return np.concatenate([xyz_like, ang_tiled], axis=2)

def add_elbow_angles(xyz_like):
    elbows = [(11,13,15), (12,14,16)]
    feats = [angle_cos(xyz_like[:,a,:], xyz_like[:,b,:], xyz_like[:,c,:]) for a,b,c in elbows]
    ang = np.concatenate(feats, axis=1)
    ang_tiled = np.repeat(ang[:,None,:], xyz_like.shape[1], axis=1)
    return np.concatenate([xyz_like, ang_tiled], axis=2)

def add_face_proximity(xyz_like):
    face_ids = [0,1,2,3,4,5,6,7,8,9,10]
    wl, wr = 15, 16
    pos = _xyz_only(xyz_like)
    face = pos[:, face_ids, :]
    lw  = pos[:, wl, :]
    rw  = pos[:, wr, :]
    d_l = np.linalg.norm(face - lw[:,None,:], axis=2).min(axis=1, keepdims=True)
    d_r = np.linalg.norm(face - rw[:,None,:], axis=2).min(axis=1, keepdims=True)
    prox = np.concatenate([d_l, d_r], axis=1)
    prox_tiled = np.repeat(prox[:,None,:], xyz_like.shape[1], axis=1)
    return np.concatenate([xyz_like, prox_tiled], axis=2)

def slice_windows(feat, seq_len=96, stride=48):
    T = feat.shape[0]
    if T < 8:
        return []
    wins = []
    for start in range(0, max(1, T-seq_len+1), stride):
        end = start + seq_len
        chunk = feat[start:end]
        if chunk.shape[0] < seq_len:
            pad = np.repeat(chunk[-1:], seq_len - chunk.shape[0], axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
        wins.append(chunk.reshape(seq_len, -1))
    return wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--poses_dir", default="data/poses_mediapipe")
    ap.add_argument("--out_path", default="data/poses_mediapipe/dataset.npz")
    ap.add_argument("--seq_len", type=int, default=96)
    ap.add_argument("--stride", type=int, default=48)
    ap.add_argument(
        "--features", type=str, default="xyz+vel+ang+face+elbow",
        choices=[
            "xyz",
            "xyz+vel",
            "xyz+ang",
            "xyz+vel+ang",
            "xyz+vel+ang+face",
            "xyz+vel+ang+face+elbow",
            "xyz+vel+ang+handface",
            "xyz+vel+ang+face+elbow+handface",
            "xyz+vel+ang+handface+swing",
            "xyz+vel+ang+face+elbow+swing",
            "xyz+vel+ang+face+elbow+handface+swing",
        ],
    )
    args = ap.parse_args()

    df = pd.read_csv(args.labels_csv)
    label2id = {l:i for i,l in enumerate(sorted(df["label"].unique()))}

    X, y, splits = [], [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Building"):
        base = Path(row["video_path"]).stem
        npy_path = Path(args.poses_dir) / f"{base}.npy"
        if not npy_path.exists():
            continue
        arr = np.load(npy_path)
        xyz = root_center_scale(arr)

        if args.features == "xyz":
            feat = xyz
        elif args.features == "xyz+vel":
            feat = add_velocity(xyz)
        elif args.features == "xyz+ang":
            feat = add_joint_angles(xyz)
        elif args.features == "xyz+vel+ang":
            feat = add_joint_angles(add_velocity(xyz))
        elif args.features == "xyz+vel+ang+face":
            feat = add_face_proximity(add_joint_angles(add_velocity(xyz)))
        elif args.features == "xyz+vel+ang+face+elbow":
            feat = add_elbow_angles(add_face_proximity(add_joint_angles(add_velocity(xyz))))
        elif args.features == "xyz+vel+ang+handface":
            feat = add_joint_angles(add_velocity(xyz))
            feat = np.concatenate([feat, compute_handface_features(xyz)], axis=2)
        elif args.features == "xyz+vel+ang+face+elbow+handface":
            feat = add_elbow_angles(add_face_proximity(add_joint_angles(add_velocity(xyz))))
            feat = np.concatenate([feat, compute_handface_features(xyz)], axis=2)
        elif args.features == "xyz+vel+ang+handface+swing":
            feat = add_joint_angles(add_velocity(xyz))
            feat = np.concatenate([feat, compute_handface_features(xyz), compute_swing_features(xyz)], axis=2)
        elif args.features == "xyz+vel+ang+face+elbow+swing":
            feat = add_elbow_angles(add_face_proximity(add_joint_angles(add_velocity(xyz))))
            feat = np.concatenate([feat, compute_swing_features(xyz)], axis=2)
        else:
            feat = add_elbow_angles(add_face_proximity(add_joint_angles(add_velocity(xyz))))
            feat = np.concatenate([feat, compute_handface_features(xyz), compute_swing_features(xyz)], axis=2)

        wins = slice_windows(feat, args.seq_len, args.stride)
        for w in wins:
            X.append(w.astype(np.float32))
            y.append(label2id[row["label"]])
            splits.append(row["split"])

    if not X:
        raise RuntimeError("No sequences built. Check inputs.")

    X = np.stack(X, axis=0)
    y = np.array(y, dtype=np.int64)
    splits = np.array(splits)

    out = Path(args.out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=y, splits=splits)
    with open(out.with_suffix(".labels.json"), "w", encoding="utf-8") as f:
        json.dump({int(v):k for k,v in label2id.items()}, f, ensure_ascii=False, indent=2)

    print(f"Saved dataset: {out}")
    print(f"X: {X.shape}, y: {y.shape}")
    print("Splits counts:", {s:int((splits==s).sum()) for s in ["train","val","test"]})


if __name__ == "__main__":
    main()
