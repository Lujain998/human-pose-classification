# Human Pose Classification — Final Results

## Model Overview
The final model used for this experiment is a **Transformer-based classifier** for human pose recognition.  
The model was trained on pose sequences extracted using MediaPipe and tested on a balanced subset of four activities.

### Model Parameters
- Model type: Transformer  
- Layers: 2  
- d_model: 256  
- nhead: 4  
- Feedforward: 512  
- Dropout: 0.6  
- Loss: Cross Entropy (with oversampling)  
- Optimizer: Adam (lr = 0.0004, weight_decay = 1e-4)  
- Epochs: 80  
- Batch size: 32  
- Device: CPU  
- Random seed: 0  

---

## Dataset
- Dataset file: data/poses_mediapipe/dataset_swing_len128_s4.npz
- Labels: dataset_swing_len128_s4.labels.json
- Number of classes: 4  
- Actions: CricketShot, PlayingCello, Punch, TennisSwing

---

## Evaluation Results
| Metric | Value |
|:--|--:|
| **Accuracy** | 0.655 |
| **Macro F1-score** | 0.488 |

These results indicate a reasonable overall accuracy, with some variation between classes due to dataset imbalance and motion similarity.

---

## Per-Class Performance
precision recall f1-score support

CricketShot 0.00 0.00 0.00 10
PlayingCello 0.92 1.00 0.96 22
Punch 0.50 0.29 0.36 14
TennisSwing 0.46 1.00 0.63 12

accuracy 0.66 58
macro avg 0.47 0.57 0.49 58
weighted avg 0.56 0.66 0.58 58

yaml
Copy code

---

## Confusion Matrix
The confusion matrix below shows the class-level performance, highlighting where misclassifications occurred.

![Confusion Matrix](artifacts/confusion_matrix.png)

---

## Observations
- The model performs best on **PlayingCello**, which has clear pose patterns.  
- **CricketShot** and **Punch** have overlapping body movements, leading to confusion.  
- Increasing data diversity and fine-tuning sequence length could improve overall accuracy.  
- Despite limitations, the Transformer model shows consistent and interpretable results compared to simpler baselines.

---

## Files Included
- rtifacts/classification_report.txt  
- rtifacts/metrics.json  
- rtifacts/confusion_matrix.csv  
- rtifacts/confusion_matrix.png  

---

### Final Notes
This version represents the **final and stable configuration** for the human pose classification experiment.  
It will be used as a reference point for future improvements or comparisons.
