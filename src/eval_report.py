import numpy as np
import torch as T
import json, os, csv
from sklearn.metrics import classification_report, confusion_matrix
from src.models.transformer import PoseTransformer

def main():
    # Paths
    dataset_path = r'.\data\poses_mediapipe\dataset_balanced_fe_len160.npz'
    labels_path = r'.\data\poses_mediapipe\dataset.labels.json'
    checkpoint_path = r'.\models\best_transformer.pt'

    # Load data
    d = np.load(dataset_path, allow_pickle=True)
    X, y, splits = d['X'], d['y'], d['splits']
    test_idx = np.where(splits == 'test')[0] if isinstance(splits[0], str) else d['splits'].item()['test']
    Xt, yt = X[test_idx], y[test_idx]

    # Load labels
    labels = json.load(open(labels_path))
    if labels and str(next(iter(labels))).isdigit():
        id2lbl = {int(k): v for k, v in labels.items()}
    else:
        id2lbl = {int(v): k for k, v in labels.items()}

    # Load model
    model = PoseTransformer(
        input_size=X.shape[2],
        d_model=256,
        nhead=4,
        tf_layers=2,
        ff=512,
        dropout=0.5,
        num_classes=len(id2lbl)
    )
    model.load_state_dict(T.load(checkpoint_path, map_location='cpu'))
    model.eval()

    # Predictions
    with T.no_grad():
        preds = model(T.tensor(Xt, dtype=T.float32)).argmax(1).numpy()

    # Reports
    rep = classification_report(
        yt, preds,
        target_names=[id2lbl[i] for i in range(len(id2lbl))],
        output_dict=True
    )
    cm = confusion_matrix(yt, preds)

    os.makedirs('artifacts', exist_ok=True)

    # Save JSON report
    with open(r'artifacts\classification_report.json', 'w') as f:
        json.dump(rep, f, indent=2)

    # Save confusion matrix as CSV
    with open(r'artifacts\confusion_matrix.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        header = [''] + [id2lbl[i] for i in range(len(id2lbl))]
        writer.writerow(header)
        for i in range(len(id2lbl)):
            writer.writerow([id2lbl[i]] + list(cm[i]))

    print("✅ Saved artifacts/classification_report.json & artifacts/confusion_matrix.csv")

if __name__ == "__main__":
    main()
