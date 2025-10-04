# Human Pose Classification (Video → Pose → Sequence → Model)
This repository provides a complete, reproducible pipeline for classifying human actions from short videos using pose estimation and deep learning.  
It covers every step — from extracting keypoints with **MediaPipe** to training and evaluating a **Transformer-based sequence model** in PyTorch

End-to-end pipeline:
1) Extract poses from videos using MediaPipe → Convert raw videos into pose landmarks using MediaPipe
2) Build fixed-length pose sequences → Organize extracted poses into fixed-length sequences
3) Train sequence models (LSTM baseline)  → Train deep sequence models (LSTM baseline or Transformer)
4) Evaluate (Accuracy, Macro-F1)  → Compute Accuracy, Macro-F1, and Confusion Matrix 

## Quickstart
### Training (PowerShell)
python -m src.train ^
  --model transformer ^
  --loss ce ^
  --oversample ^
  --dataset .\data\poses_mediapipe\dataset_swing_len128_s4.npz ^
  --labels_json .\data\poses_mediapipe\dataset_swing_len128_s4.labels.json ^
  --epochs 80 ^
  --batch_size 32 ^
  --lr 0.0004 ^
  --weight_decay 1e-4 ^
  --save_dir .\models ^
  --d_model 256 ^
  --nhead 4 ^
  --tf_layers 2 ^
  --ff 512 ^
  --dropout 0.6 ^
  --Seed 0

### Evaluating (PowerShell)
python -m src.evaluate \
  --model transformer \
  --dataset ./data/poses_mediapipe/dataset_swing_len128_s4.npz \
  --labels_json ./data/poses_mediapipe/dataset_swing_len128_s4.labels.json \
  --checkpoint ./models/best_transformer.pt \
  --split test \
  --d_model 256 --nhead 4 --tf_layers 2 --ff 512 --dropout 0.6 \
  --Seed 0

### Results Summary
Metric	Value
Accuracy	0.655
Macro F1	0.488

Best setup:
Transformer model
Oversampling enabled
CrossEntropy loss
Seed = 0 (reproducible training)
See RESULTS.md
 for detailed metrics and confusion matrix.

### Technologies Used
Python 3.10
PyTorch
MediaPipe
scikit-learn, NumPy, Matplotlib

### Next Steps

Add real-time or video-based inference (infer_video.py)
Improve class balance and augmentation
Deploy as a small web demo (Streamlit / Gradio)