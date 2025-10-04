# scripts/build_from_eval.py
import re, json, csv, math
from pathlib import Path

ART = Path("artifacts")
RAW = ART / "eval_raw.txt"
ART.mkdir(parents=True, exist_ok=True)
text = RAW.read_text(encoding="utf-8", errors="ignore")

def grab_float(labels):
    for lab in labels:
        m = re.search(fr"(?mi)^{re.escape(lab)}\s*:\s*([0-9]*\.?[0-9]+)", text)
        if m: return float(m.group(1))
    return None

# 1) metrics.json
metrics = {
    "split": "test",
    "accuracy": grab_float(["Accuracy"]),
    "macro_f1": grab_float(["Macro-F1", "Macro F1"]),
}
(ART/"metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

# 2) classification_report.txt
rep = ""
m1 = re.search(r"(?mi)^Classification report:\s*$", text)
m2 = re.search(r"(?mi)^Confusion matrix:\s*$", text)
if m1 and m2 and m2.start() > m1.end():
    rep = text[m1.end():m2.start()].strip()
else:
    m = re.search(r"(?ims)^\s*precision\s+recall\s+f1-?score\s+support\s*$.*?weighted avg.*?\n", text)
    if m: rep = m.group(0).strip()
(ART/"classification_report.txt").write_text(rep, encoding="utf-8")

# 3) Confusion matrix → parse numbers only, reshape to square
cm_nums = []
if m2:
    after = text[m2.end():]
    # خذ كل الأرقام (تعمل سواء فيها فواصل أو مسافات)
    cm_nums = [int(x) for x in re.findall(r"-?\d+", after)]

cm = None
if cm_nums:
    n = int(math.isqrt(len(cm_nums)))
    if n*n == len(cm_nums):
        # مصفوفة مربعة كاملة
        cm = [cm_nums[i*n:(i+1)*n] for i in range(n)]
    else:
        # محاولة ثانية: قص على 4 أعمدة (شائع)
        if len(cm_nums) % 4 == 0:
            n = 4
            rows = len(cm_nums) // 4
            cm = [cm_nums[i*4:(i+1)*4] for i in range(rows)]

if cm:
    # CSV
    with open(ART/"confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(cm)
    # PNG
    import numpy as np, matplotlib.pyplot as plt
    cm_np = np.array(cm, dtype=int)
    plt.figure(figsize=(6,5))
    plt.imshow(cm_np, interpolation='nearest')
    plt.title("Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("True")
    for i in range(cm_np.shape[0]):
        for j in range(cm_np.shape[1]):
            plt.text(j, i, str(cm_np[i, j]), ha="center", va="center")
    plt.tight_layout(); plt.savefig(ART/"confusion_matrix.png", dpi=150); plt.close()
    print("Wrote: metrics.json, classification_report.txt, confusion_matrix.csv, confusion_matrix.png")
else:
    from pathlib import Path
csv_path = ART / "confusion_matrix.csv"
png_path = ART / "confusion_matrix.png"

if cm is None and csv_path.exists():
    import numpy as np, matplotlib.pyplot as plt, csv
    with csv_path.open() as f:
        cm = [ [int(x) for x in row] for row in csv.reader(f) ]

if cm:
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(cm)
    import numpy as np, matplotlib.pyplot as plt
    cm_np = np.array(cm, dtype=int)
    plt.figure(figsize=(6,5))
    plt.imshow(cm_np, interpolation='nearest')
    plt.title("Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("True")
    for i in range(cm_np.shape[0]):
        for j in range(cm_np.shape[1]):
            plt.text(j, i, str(cm_np[i, j]), ha="center", va="center")
    plt.tight_layout(); plt.savefig(png_path, dpi=150); plt.close()
    print("Wrote: metrics.json, classification_report.txt, confusion_matrix.csv, confusion_matrix.png")
else:
    print("Parsed metrics/report. Still could not parse confusion matrix (check eval_raw.txt).")

    print("Parsed metrics/report. Still could not parse confusion matrix (check eval_raw.txt).")
