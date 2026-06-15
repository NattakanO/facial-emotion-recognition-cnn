# Facial Emotion Recognition — CNN with PyTorch

A deep learning project that classifies human facial expressions into six emotion categories using a fine-tuned ResNet CNN with PyTorch. The model handles class imbalance through weighted loss, applies data augmentation to improve generalisation, and is monitored with TensorBoard.

---

## Demo

> Classifies a face image into one of: **Happy · Sad · Fear · Anger · Disgust · Pain**

---

## Results

| Metric               | Score     |
| -------------------- | --------- |
| Accuracy             | 0.508     |
| Macro F1-Score       | 0.488     |
| Precision            | 0.487     |
| Recall               | 0.495     |
| ROC-AUC (OvR, macro) | **0.797** |

**Best class:** Happy (F1 = 0.610)  
**Hardest class:** Angry (F1 = 0.329) — often confused with Disgust due to similar facial muscle patterns

---

## Project Structure

```
facial-emotion-recognition-cnn/
│
├── facial-emotion-recognition-cnn.ipynb   # Main notebook
├── README.md
└── runs/                                  # TensorBoard logs
    └── final_model_logs/
        ├── train/
        └── val/
```

---

## Tech Stack

| Category      | Tools                                        |
| ------------- | -------------------------------------------- |
| Deep Learning | PyTorch, torchvision, torchinfo              |
| Model         | ResNet (pretrained, fine-tuned)              |
| Data          | torchvision.datasets.ImageFolder             |
| Preprocessing | torchvision.transforms v2                    |
| Evaluation    | scikit-learn (F1, ROC-AUC, confusion matrix) |
| Monitoring    | TensorBoard                                  |
| Environment   | Google Colab + Google Drive                  |

---

## Problem

Classifying human facial expressions is a challenging computer vision task because:

- Emotions like **Angry** and **Disgust** share similar muscle movements (furrowed brows, tense jaw)
- Emotions like **Sad** and **Fear** overlap visually, especially under poor lighting or occlusion
- Small datasets increase the risk of overfitting

This project explores how transfer learning, data augmentation, and class reweighting can address these challenges on a limited dataset of 1,198 images.

---

## Dataset

- **Total images:** 1,198 facial expression images
- **Classes:** 6 emotions (Happy, Sad, Anger, Disgust, Fear, Pain)
- **Split:** 80% train / 10% validation / 10% test (stratified)

| Emotion | Count | %   |
| ------- | ----- | --- |
| Happy   | 230   | 19% |
| Sad     | 225   | 18% |
| Anger   | 215   | 18% |
| Disgust | 200   | 17% |
| Pain    | 170   | 14% |
| Fear    | 165   | 14% |

The dataset has mild class imbalance — Fear and Pain are underrepresented. This was addressed using **class-weighted loss**.

---

## Approach

### 1. Transfer Learning

Fine-tuned a pretrained ResNet backbone (ImageNet weights) to reduce overfitting on a small dataset. Only the final classification head was retrained initially.

### 2. Data Augmentation

Applied during training only:

- `RandomResizedCrop(224×224, scale=0.5–1.0)`
- `RandomHorizontalFlip(p=0.5)`
- Normalisation with ImageNet stats: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`

### 3. Class Reweighting

Used inverse class frequency as loss weights in `CrossEntropyLoss`, giving more gradient influence to underrepresented classes (Fear, Pain).

### 4. Regularisation

- **Dropout (p=0.5)** before the final classifier layer
- **Weight decay (L2)** in the Adam optimiser
- **ReduceLROnPlateau** scheduler — halves learning rate when validation F1 plateaus
- **Early stopping** based on best validation F1

### 5. Monitoring

Tracked Loss, Accuracy, Macro F1, Precision, Recall, and ROC-AUC across all epochs using TensorBoard.

---

## Key Findings

- **ROC-AUC of 0.797** indicates the model has reasonable discriminative ability across all classes despite the small dataset
- **Angry and Disgust** are the hardest to separate — both involve similar facial muscle activations (furrowed brows, tense expressions)
- **Increasing model complexity** (adding more layers) did not improve performance — it increased overfitting instead
- **Class reweighting** improved F1 on minority classes (Fear, Pain) without changing the dataset size
- Monitoring with **confusion matrix + TensorBoard** was essential to detect overfitting and guide improvements

---

## How to Run

### 1. Clone the repo

```bash
git clone https://github.com/your-username/facial-emotion-recognition-cnn.git
```

### 2. Install dependencies

```bash
pip install torch torchvision torchinfo scikit-learn matplotlib tensorboard
```

### 3. Prepare the dataset

Organise images into class folders:

```
dataset/
├── happy/
├── sad/
├── anger/
├── disgust/
├── fear/
└── pain/
```

### 4. Run the notebook

Open `facial-emotion-recognition-cnn.ipynb` in Jupyter or Google Colab and update the `BASE` path to your dataset location.

### 5. View TensorBoard logs

```bash
tensorboard --logdir runs/final_model_logs
```

---

## Author

**Mook Nattakan**  
[LinkedIn](https://linkedin.com/in/your-profile) · [GitHub](https://github.com/your-username) · [Portfolio](https://mook-nattakan.vercel.app)
