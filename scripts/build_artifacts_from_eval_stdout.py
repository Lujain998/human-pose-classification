import re, os, json, csv
from pathlib import Path

RAW_PATH = Path("artifacts/eval_raw.txt")
ART_DIR  = Path("artifacts")
ART_DIR.mkdir(parents=True, exist_ok=True)

text = RAW_PATH.read_text(encoding="utf-8", errors="ignore")

# 1) استخراج Accuracy و Macro-F1
acc_m = re.search(r"Accuracy:\s*([0-9]*\.?[0-9]+)", text)
f1_m  = re.search(r"Macro-F1:\s*([0-9]*\.?[0-9]+)", text)
accuracy = float(acc_m.group(1)) if acc_m else None
macro_f1 = float(f1_m.group(1)) if f1_m else None

# 2) استخراج classification report
# نأخذ من السطر الذي يبدأ بـ 'precision' وحتى أول سطر فارغ بعدها أو نهاية البلوك
report_block = ""
start = re.search(r"(?im)^precision\s+recall\s+f1-score\s+support\s*$", text)
if start:
    # خذ من البداية حتى نهاية البلوك (نقف عند سطرين فارغين أو نهاية الملف)
    report_block = text[start.start():]
    # قص عند أول سطر فارغ متتاليين أو عند عبارة "Confusion matrix:"
    cut_re = re.search(r"(?im)^\s*$\s*^\s*$|(?im)^Confusion matrix:", report_block)
    if cut_re:
        report_block = report_block[:cut_re.start()]
report_block = report_block.strip()

# 3) استخراج مصفوفة الالتباس (سطر/سطرين بشكل [[..] ...])
matrix_block = ""
mat_start = re.search(r"(?im)^Confusion matrix:\s*$", text)
if mat_start:
    after = text[mat_start.end():]
    # ابحث عن أول كتلة بين [ ]
    mat_lines = []
    started = False
    for line in after.splitlines():
        line_stripped = line.strip()
        if line_stripped.startswith("["):
            started = True
            mat_lines.append(line_stripped)
            # اذا اكتمل القوسين ]]
            if line_stripped.endswith("]]"):
                break
        elif started:
            mat_lines.append(line_stripped)
            if line_stripped.endswith("]]"):
                break
    matrix_block = "\n".join(mat_lines).strip()

# 4) حفظ classification_report.txt
(Path(ART_DIR / "classification_report.txt")
    .write_text(report_block, encoding="utf-8"))

# 5) تحويل المصفوفة إلى CSV + PNG
# سنحوّل النص إلى قائمة قوائم
import ast
import numpy as np
cm = None
if matrix_block:
    try:
        # أزل أي نص زائد قبل أول '[' وبعد آخر ']'
        first = matrix_block.find('[')
        last  = matrix_block.rfind(']')
        content = matrix_block[first:last+1]
        arr = ast.literal_eval(content)  # يحول النص إلى list
        cm = np.array(arr, dtype=int)
        # CSV
        with open(ART_DIR / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(cm.tolist())
        # PNG (ماتلاب)
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6,5))
        plt.imshow(cm, interpolation='nearest')
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]), ha="center", va="center")
        plt.tight_layout()
        plt.savefig(ART_DIR / "confusion_matrix.png", dpi=150)
        plt.close()
    except Exception as e:
        print("Failed to parse confusion matrix:", e)

# 6) حفظ metrics.json
metrics = {
    "split": "test",
    "accuracy": accuracy,
    "macro_f1": macro_f1
}
(Path(ART_DIR / "metrics.json")
    .write_text(json.dumps(metrics, indent=2), encoding="utf-8"))

print("Artifacts written to:", ART_DIR)
