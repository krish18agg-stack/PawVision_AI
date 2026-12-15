<div align="center">

# 🐶🐱 Cats vs. Dogs Image Classifier

### Convolutional Neural Networks built from scratch in PyTorch

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Dogs%20vs.%20Cats%20Redux-20BEFF?logo=kaggle&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-86.16%25-brightgreen)

*Look at a photo. Decide: **cat** or **dog**?*

</div>

---

## 📌 Overview

This project trains **two Convolutional Neural Networks from scratch** to classify photos as cats or dogs, using the Kaggle competition [*Dogs vs. Cats Redux: Kernels Edition*](https://www.kaggle.com/competitions/dogs-vs-cats-redux-kernels-edition).

It is a complete, end-to-end deep learning workflow: data download, quality checks, EDA, de-duplication, a leakage-safe stratified split, a custom PyTorch data pipeline, model training, detailed evaluation, inference, and a ready-to-submit Kaggle file.

| | |
|---|---|
| **Task** | Binary image classification (cat vs. dog) |
| **Data** | 25,000 labelled training images + 12,500 unlabelled test images |
| **Framework** | PyTorch (Apple-silicon `mps` GPU, falls back to CPU) |
| **Best model** | Wider CNN (`CNN2`), **86.16 %** test accuracy |

---

## 🏆 Results

| Model | Architecture | Parameters | Test Accuracy |
|---|---|---|---|
| **Model 1** – Baseline CNN | 3 conv blocks (32 → 64 → 128 filters) | ~0.62 M | **86.00 %** |
| **Model 2** – Wider CNN ⭐ | 3 conv blocks (64 → 128 → 256 filters) | ~1.42 M | **86.16 %** |

Evaluated on a held-out, stratified test set of **3,750 images** that the models never saw during training or tuning.

### Key takeaways

- 🔍 **Width gave almost no gain.** Model 2 is only 0.16 pp better (about 6 images), which is within run-to-run noise, despite having more than twice the parameters.
- ⚖️ **The models make different mistakes.** Model 1 is stronger on dogs (recall 0.90 vs 0.81); Model 2 is stronger on cats (recall 0.91 vs 0.82).
- 📈 **Mild over-fitting.** Training loss keeps dropping (0.67 → 0.29) faster than validation accuracy improves (63.7 % → 84.1 % for Model 1), a signal that augmentation and regularisation are the next step.

---

## 🔄 Project Workflow

```
Download ➜ Build DataFrame ➜ Quality checks ➜ EDA ➜ De-duplicate ➜ Colour check
      ➜ Stratified split ➜ PyTorch pipeline ➜ Train 2 CNNs ➜ Evaluate ➜ Predict & export
```

| # | Stage | What happens |
|---|---|---|
| 1 | **Setup** | Authenticate with `kagglehub`, download and extract `train.zip` / `test.zip` |
| 2 | **DataFrame** | Labels are parsed from filenames (`cat.123.jpg` → `cat`) |
| 3 | **Data quality** | All files are `.jpg`; `Image.verify()` finds **0 corrupted images** |
| 4 | **EDA** | Class balance, random samples, image sizes (32–1050 px), aspect ratios |
| 5 | **De-duplication** | SHA-256 hashing removes **6 exact duplicates** → 24,994 images |
| 6 | **Colour mode** | All images confirmed `RGB` (3 channels) |
| 7 | **Split** | Stratified **70 / 15 / 15** train / val / test, `random_state=42` |
| 8 | **Data pipeline** | Custom `Dataset` with lazy loading, `DataLoader` with batch size 32, images resized to 224 × 224 |
| 9–10 | **Modelling** | Baseline CNN and wider CNN, 10 epochs each |
| 11 | **Evaluation** | Confusion matrices, precision / recall / F1, model comparison |
| 12 | **Inference** | Single-image prediction, Kaggle `submission.csv`, saved weights |

---

## 🧠 Model Architecture

Both networks share the same design; Model 2 simply doubles the filter counts.

```
Input  3 × 224 × 224
 │
 ├─ Conv 3×3 → ReLU → MaxPool 2×2      (32  | 64  filters)
 ├─ Conv 3×3 → ReLU → MaxPool 2×2      (64  | 128 filters)
 ├─ Conv 3×3 → ReLU → MaxPool 2×2      (128 | 256 filters)
 ├─ AdaptiveAvgPool → 4 × 4
 │
 ├─ Flatten
 ├─ Linear → 256 → ReLU
 └─ Linear → 2 logits   (cat, dog)
```

**Training setup:** `CrossEntropyLoss` · Adam (`lr = 0.001`) · batch size 32 · 10 epochs · device `mps` or `cpu`.

---

## 📊 Dataset Insights

- ✅ **Perfectly balanced:** 12,497 cats and 12,497 dogs after cleaning
- ✅ **No corrupted files** and **no mixed formats**
- 📐 **Highly variable resolution:** median ≈ 447 × 374 px, so everything is resized to a fixed 224 × 224
- 🔁 **6 byte-identical duplicates removed** to prevent train/test leakage
- 🎨 **Shape does not leak the label:** both classes have similar aspect-ratio distributions

---

## 🚀 Getting Started

### 1. Clone and install

```bash
git clone <https://github.com/krish18agg-stack/PawVision_AI.git>
cd <your-repo-folder>

pip install torch torchvision pandas numpy matplotlib seaborn scikit-learn pillow kagglehub jupyter
```

### 2. Set up Kaggle access

1. Create a Kaggle account and generate an **API token**.
2. **Accept the competition rules** on the [competition page](https://www.kaggle.com/competitions/dogs-vs-cats-redux-kernels-edition). Downloads are refused otherwise.
3. Run `kagglehub.login()` in the first notebook cell and enter your credentials.

### 3. Run the notebook

```bash
jupyter notebook Dogs_vs_Cats_CNN.ipynb
```

The data is downloaded and extracted automatically (and cached after the first run).

### 4. Predict with the saved model

```python
import torch

model = CNN2().to(device)
model.load_state_dict(torch.load("cat_dog_cnn.pt", map_location=device))
model.eval()

predict_image("/path/to/my_photo.jpg")   # shows the image with class + confidence
```

---

## 📁 Outputs

| File | Description |
|---|---|
| `Dogs_vs_Cats_CNN.ipynb` | Full, documented notebook |
| `cat_dog_cnn.pt` | Trained weights of the final model (Model 2) |
| `submission.csv` | Kaggle submission: `id`, `label` = probability of *dog*, clipped to `[0.02, 0.98]` to limit log-loss penalties |

---

## ⚠️ Limitations

- CNNs are trained **from scratch on only ~17.5k images**, with mild over-fitting visible.
- Resizing to a square **distorts aspect ratio**.
- Hash-based de-duplication only catches **byte-identical** files, not resized or re-compressed near-duplicates.
- No data augmentation is used in these two models.

---

## 🔭 Next Steps

- [ ] **Data augmentation** (flips, rotations, colour jitter)
- [ ] **Regularisation:** dropout, batch normalisation, weight decay
- [ ] **Transfer learning** with a pretrained ResNet or EfficientNet, which typically reaches 95 %+ on this dataset
- [ ] **Learning-rate scheduling** and early stopping
- [ ] **Perceptual hashing** for near-duplicate detection
- [ ] **Grad-CAM** visualisations to see what the network looks at
- [ ] Wrap the model in a **Streamlit / Gradio** demo app

---

## 🙏 Acknowledgements

- Dataset: [Kaggle – Dogs vs. Cats Redux: Kernels Edition](https://www.kaggle.com/competitions/dogs-vs-cats-redux-kernels-edition)
- Built with [PyTorch](https://pytorch.org/), [scikit-learn](https://scikit-learn.org/), [Pandas](https://pandas.pydata.org/), and [Seaborn](https://seaborn.pydata.org/)

---

<div align="center">

⭐ If you found this project useful, consider giving it a star!

</div>
