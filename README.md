# Transfer Learning Classifier

Compares feature extraction vs full fine-tuning on ResNet-18 and MobileNetV2 for 5-class image classification.

## Experiments
1. ResNet-18 — Feature Extraction (frozen backbone)
2. ResNet-18 — Full Fine-tuning
3. MobileNetV2 — Feature Extraction
4. MobileNetV2 — Full Fine-tuning

## Setup

```bash
pip install -r requirements.txt
python main.py
```

Uses synthetic color-pattern images. Pretrained weights downloaded automatically (requires internet).

## Output
- `comparison.png` — accuracy curves + final bar chart
- `features.png` — PCA visualization of extracted features
- `best_transfer_model.pth` — saved best model

## Key Insight
Feature extraction trains only the classification head (fast, fewer params). Fine-tuning updates all weights (slower, often better accuracy).
