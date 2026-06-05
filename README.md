# Deepfake Image Detection: Xception vs InceptionV3 vs ResNet-50

A comparative study of three pretrained CNN architectures for deepfake image detection (Real vs Fake) using transfer learning.

## Notebooks

| File | Model |
|---|---|
| `Xception.ipynb` | Xception (all layers frozen) |
| `InceptionV3.ipynb` | InceptionV3 (last 20 layers unfrozen) |
| `ResNet50.ipynb` | ResNet-50 (all layers frozen) |

---

## Dataset

| Split | Images |
|---|---|
| Train | 140,002 |
| Validation | 39,428 |
| Test | 10,905 |
| Task | Binary classification (Real vs Fake) |

---

## Architecture & Training Configuration

| Setting | Xception | InceptionV3 | ResNet-50 |
|---|---|---|---|
| Base model | `Xception` (ImageNet) | `InceptionV3` (ImageNet) | `ResNet50` (ImageNet) |
| Input size | 299×299×3 | 299×299×3 | 128×128×3 |
| Frozen layers | All | All except last 20 | All |
| Added head | GAP → Dense(1, sigmoid) | GAP → Dense → Dense(1, sigmoid) | GAP → Dense → Dropout → Dense(2, softmax) |
| Output type | Binary (sigmoid) | Binary (sigmoid) | Categorical (softmax) |
| Learning rate | 0.000001 | 0.01 | Adam default |
| Optimizer | Adam | Adam | Adam |
| Loss | Binary crossentropy | Binary crossentropy | Categorical crossentropy |
| Batch size | — | — | 64 |
| Epochs | 10 | 10 | 10 |

---

## Results

| Metric | Xception | InceptionV3 | ResNet-50 |
|---|---|---|---|
| **Test Accuracy** | 84.49% | 80.59% | **85.26%** |
| Test Loss | 0.3615 | 1.3863 | **0.3955** |
| F1 Score | **0.8408** | 0.7777 | — |
| ROC AUC | — | — | **0.8523** |
| AP Score | — | — | 0.8126 |
| G-mean | **0.8446** | 0.7959 | — |
| Error Rate | **0.1551** | 0.1941 | 0.1474 |
| Sensitivity (TPR) | **0.8251** | 0.6843 | — |
| Specificity (TNR) | 0.8645 | **0.9257** | — |

---

## Key Observations

**ResNet-50 achieves the highest test accuracy (85.26%)**, edging out Xception (84.49%) while using a smaller input size (128×128 vs 299×299) and larger batch size (64), making it more computationally efficient.

**InceptionV3 underperforms due to overfitting.** Its test loss (1.3863) is far higher than its training loss (~0.26). The aggressive learning rate (0.01) combined with unfreezing the last 20 layers caused the model to overfit. Both Xception and ResNet-50 avoided this with fully-frozen bases.

**Sensitivity matters most for deepfake detection.** A model that misses fake images is a failure for a detection system. InceptionV3's low sensitivity (0.6843) makes it unreliable. Xception's balanced sensitivity (0.8251) and ResNet-50's strong overall accuracy make them the better choices.

**ResNet-50 extra feature:** includes a real-time single-image prediction cell — useful for testing the model on arbitrary images after training.

**Recommendation:** ResNet-50 is the best overall performer. Xception is a close second with more balanced sensitivity/specificity metrics. InceptionV3 needs a lower learning rate and regularization to be competitive.

---

## Requirements

```bash
pip install tensorflow keras scikit-learn numpy pandas matplotlib seaborn opencv-python pillow
```

## Usage

1. Place the dataset under `Dataset/Train`, `Dataset/Validation`, `Dataset/Test` with subfolders `Real/` and `Fake/`
2. Open any notebook in Jupyter or Google Colab
3. Run cells sequentially

A GPU is strongly recommended for training.
