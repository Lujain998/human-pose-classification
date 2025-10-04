import os, argparse, cv2, numpy as np, mediapipe as mp, pandas as pd
from pathlib import Path
from tqdm import tqdm

mp_pose = mp.solutions.pose

def extract_one(video_path: str, sample_every: int = 2):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    seq = []
    with mp_pose.Pose(static_image_mode=False) as pose:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % sample_every != 0:
                i += 1; continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                arr = np.array([[p.x, p.y, p.z, p.visibility] for p in lm], dtype=np.float32)  # (33,4)
                seq.append(arr)
            i += 1
    cap.release()
    if not seq:
        return None
    return np.stack(seq, axis=0)  # (T,33,4)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--out_dir", default="data/poses_mediapipe")
    ap.add_argument("--sample_every", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.labels_csv)
    videos = df["video_path"].drop_duplicates().tolist()

    for vp in tqdm(videos, desc="Extracting"):
        base = Path(vp).stem
        outp = os.path.join(args.out_dir, base + ".npy")
        if os.path.exists(outp):
            continue
        arr = extract_one(vp, args.sample_every)
        if arr is None:
            print(f"[WARN] no poses: {vp}")
            continue
        np.save(outp, arr)
    print("Done.")

if __name__ == "__main__":
    main()
