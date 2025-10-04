import re, os, json, csv, ast
from pathlib import Path

ART = Path("artifacts")
RAW = ART / "eval_raw.txt"
ART.mkdir(exist_ok=True, parents=True)

text = RAW.read_text(encoding="utf-8", errors="ignore")

# -------- 1) metrics.json (يعتمد على الصيغة التي عندك) --------
# يدعم: "Accuracy: <num>" و "Macro-F1: <num>" أو "Macro F1: <num>"
def grab_float(label_variants):
    for lab in label_variants:
        m = re.search(fr"(?im)^{re.escape(lab)}\s*:\s*([0-9]*\.?[0-9]+)", text)
        if m:
            return float(m.group(1))
    return None

metrics = {
    "split": "test",
    "accuracy": grab_float(["Accuracy"]),
    "macro_f1": grab_float(["Macro-F1", "Macro F1"]),
}
(ART / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

# -------- 2) classification_report.txt --------
# نلتقط ما بين "Classification report:" و"Confusion matrix:"
report = ""
rep_start = re.search(r"(?im)^Classification report:\s*$", text)
cm_start  = re.search(r"(?im)^Confusion matrix:\s*$", text)
if rep_start and cm_start and cm_start.start() > rep_start.end():
    block = text[rep_start.end():cm_start.start()]
    report = block.strip()
# احتياط: إن ما لُقي "Classification report:" استخدم جدول precision.. حتى قبل Confusion matrix
if not report:
    hdr = re.search(r"(?im)^\s*precision\s+recall\s+f1-?score\s+support\s*$", text)
    if hdr:
        tail = text[hdr.start():]
        stop = re.search(r"(?im)^\s*Confusion matrix:\s*$", tail)
        report = tail[:stop.start()] if stop else tail
        report = report.strip()

(ART / "classification_report.txt").write_text(report, encoding="utf-8")

# -------- 3) Confusion Matrix → CSV + PNG --------
cm_csv = ART / "confusion_matrix.csv"
cm_png = ART / "confusion_matrix.png"

mat_text = ""
if cm_start:
    after = text[cm_start.end():].strip()
    b1 = after.find('['); b2 = after.rfind(']')
    if b1 != -1 and b2 != -1 and b2 > b1:
        mat_text = after[b1:b2+1]

cm = None
if mat_text:
    try:
        arr = ast.literal_eval(mat_text)
        if isinstance(arr, list) and isinstance(arr[0], list):
            cm = arr
    except Exception:
        cm = None

if cm:
    # CSV
    with open(cm_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(cm)

    # PNG (بدون ألوان مخصصة)
    import matplotlib.pyplot as plt, numpy as np
    cm_np = np.array(cm, dtype=int)
    plt.figure(figsize=(6,5))
    plt.imshow(cm_np, interpolation='nearest')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted"); plt.ylabel("True")
    for i in range(cm_np.shape[0]):
        for j in range(cm_np.shape[1]):
            plt.text(j, i, str(cm_np[i, j]), ha="center", va="center")
    plt.tight_layout(); plt.savefig(cm_png, dpi=150); plt.close()
    print("Wrote:", cm_csv, "and", cm_png)
else:
    print("Could not parse confusion matrix from eval_raw.txt")
