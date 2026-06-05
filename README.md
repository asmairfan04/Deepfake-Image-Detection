# Deepfake Image Detection: Xception vs InceptionV3

A comparative study of two pretrained CNN architectures for deepfake image detection (real vs fake) using transfer learning.

## Notebooks

| File | Model |
|---|---|
| `Xception.ipynb` | Xception (all layers frozen) |
| `InceptionV3.ipynb` | InceptionV3 (last 20 layers unfrozen) |

---

## Dataset

| Split | Images |
|---|---|
| Train | 140,002 |
| Validation | 39,428 |
| Test | 10,905 |
| Task | Binary classification (Real vs Fake) |
| Input size | 299×299×3 |

---

## Architecture & Training Configuration

| Setting | Xception | InceptionV3 |
|---|---|---|
| Base model | `Xception` (ImageNet) | `InceptionV3` (ImageNet) |
| Frozen layers | All layers frozen | All frozen except last 20 |
| Added head | GAP → Dense(1, sigmoid) | GAP → Dense → Dense(1, sigmoid) |
| Learning rate | 0.000001 | 0.01 |
| Optimizer | Adam | Adam |
| Loss | Binary crossentropy | Binary crossentropy |
| Epochs | 10 | 10 |

---

## Results

| Metric | Xception | InceptionV3 |
|---|---|---|
| **Test Accuracy** | **84.49%** | 80.59% |
| Test Loss | **0.3615** | 1.3863 |
| F1 Score | **0.8408** | 0.7777 |
| G-mean | **0.8446** | 0.7959 |
| F-measure | **0.8443** | 0.7869 |
| Error Rate | **0.1551** | 0.1941 |
| Sensitivity (TPR) | **0.8251** | 0.6843 |
| Specificity (TNR) | 0.8645 | **0.9257** |

---

## Key Observations

**Xception outperforms overall.** It achieves higher accuracy (+3.9%), lower test loss, better F1, and more balanced sensitivity/specificity — using a fully-frozen feature extractor with a conservative learning rate.

**InceptionV3 shows overfitting.** Test loss of 1.3863 far exceeds its training loss (~0.26). The aggressive learning rate (0.01) combined with unfreezing the last 20 layers caused the model to overfit. Xception's LR of 0.000001 avoided this.

**Sensitivity matters for deepfake detection.** InceptionV3's low sensitivity (0.6843) means it misses ~32% of fake images — a critical failure for a detection system. Xception's balanced sensitivity (0.8251) and specificity (0.8645) make it more reliable in practice.

**Recommendation:** Xception is the better model for deepfake detection. To improve InceptionV3, reduce the learning rate to ~0.00001 and add dropout or early stopping to combat overfitting.

---

## Requirements

```bash
pip install tensorflow keras scikit-learn numpy pandas matplotlib seaborn
```

## Usage

1. Place the dataset under `Dataset/Train`, `Dataset/Validation`, `Dataset/Test` with subfolders `Real/` and `Fake/`
2. Open either notebook in Jupyter or Google Colab
3. Run cells sequentially

A GPU is strongly recommended for training.
