import numpy as np, json, torch as T
from sklearn.metrics import confusion_matrix
from src.models.transformer import PoseTransformer

ds = r'.\data\poses_mediapipe\dataset_balanced_fe_len160.npz'
labs = r'.\data\poses_mediapipe\dataset.labels.json'
ckpt = r'.\models\best_transformer.pt'

d = np.load(ds, allow_pickle=True)
X, y, s = d['X'], d['y'], d['splits']
test_idx = np.where(s=='test')[0] if isinstance(s[0], str) else d['splits'].item()['test']
Xt, yt = X[test_idx], y[test_idx]

labels = json.load(open(labs))
id2lbl = ({int(k): v for k, v in labels.items()} if labels and str(next(iter(labels))).isdigit()
          else {int(v): k for k, v in labels.items()})

m = PoseTransformer(input_size=X.shape[2], d_model=256, nhead=4, tf_layers=2, ff=512, dropout=0.5, num_classes=len(id2lbl))
m.load_state_dict(T.load(ckpt, map_location='cpu')); m.eval()
with T.no_grad():
    pred = m(T.tensor(Xt, dtype=T.float32)).argmax(1).numpy()

cm = confusion_matrix(yt, pred)
print("Confusion matrix:\n", cm)
shave_id = [k for k,v in id2lbl.items() if v=='ShavingBeard'][0]
idx = np.where(yt==shave_id)[0]
miss = idx[pred[idx] != shave_id]
print("ShavingBeard misclassified indices in test:", miss.tolist())
print("Predicted labels for those:", [id2lbl[int(p)] for p in pred[miss]])
