# Ship / No-Ship Classification in Satellite Imagery with a Lightweight CNN

![Python](https://img.shields.io/badge/Python-3.x-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c) ![Training](https://img.shields.io/badge/Training-CPU-1B6B7A)

Binary classification of small satellite images: does an 80 × 80 RGB patch contain a **ship** or not?
A compact convolutional neural network — only **116,801 parameters** — is trained **entirely on CPU**
and reaches **94.17 % accuracy** and **96.67 % recall** on the held-out test set.

## Results at a glance

Evaluation on the test set (240 images, never used for training or tuning), decision threshold 0.5,
positive class = "ship":

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Trivial classifier ("always no ship") | 75.00 % | — | 0.00 % | — |
| **ShipCNN (this project)** | **94.17 %** | **82.86 %** | **96.67 %** | **89.23 %** |

Confusion matrix: **168** true negatives · **12** false positives · **2** false negatives · **58** true positives.
Out of 60 ships, only 2 were missed — the priority for maritime surveillance is recall, which is why the
loss was weighted (`pos_weight = 3`) in favor of the minority "ship" class.

## Repository contents

| File | Description |
|---|---|
| [`classification_navires.ipynb`](./classification_navires.ipynb) | Self-contained notebook: data loading, preparation, model definition, training and evaluation |
| [`rapport_classification_navires.pdf`](./rapport_classification_navires.pdf) | Full project report (French) |
| [`presentation_classification_navires.pptx`](./presentation_classification_navires.pptx) | Oral presentation deck, 10 slides with speaker notes (French) |

## Dataset

[**Ships in Satellite Imagery**](https://huggingface.co/datasets/jonathan-roberts1/Ships-In-Satellite-Imagery)
(ShipsNet), loaded with the `datasets` library from the Hugging Face Hub:

- 4,000 RGB images of **80 × 80 pixels** (1,000 "Ship" / 3,000 "No Ship", a 25 % / 75 % imbalance);
- to keep training fast on a CPU, the project uses a **subset of 1,600 images**
  (400 "Ship" + 1,200 "No Ship"), which preserves the original class ratio;
- raw labels are inverted in the source dataset (0 = Ship, 1 = No Ship): they are flipped back so that
  **1 = Ship** is the positive class, as in the usual binary-classification convention.

## Pipeline

1. **Split** — stratified 70 / 15 / 15 (train 1,120 · validation 240 · test 240), random seed **40**
   for reproducibility;
2. **Preparation** — pixels scaled to [0, 1] (division by 255), `float32` tensors `[N, 3, 80, 80]`,
   `DataLoader`s with batches of 32 (training batches shuffled every epoch);
3. **Model** — `ShipCNN`, three convolutional blocks (3 × 3 conv, padding 1, ReLU, 2 × 2 max-pool;
   16 → 32 → 32 filters) followed by a flatten and two fully-connected layers:

| Layer | Setting | Output | Parameters |
|---|---|---|---:|
| Input | normalized RGB image | 80 × 80 × 3 | 0 |
| conv1 + ReLU + max-pool | 16 filters 3 × 3, padding 1 | 40 × 40 × 16 | 448 |
| conv2 + ReLU + max-pool | 32 filters 3 × 3, padding 1 | 20 × 20 × 32 | 4,640 |
| conv3 + ReLU + max-pool | 32 filters 3 × 3, padding 1 | 10 × 10 × 32 | 9,248 |
| Flatten | vector of 3,200 values | 3,200 | 0 |
| fc1 + ReLU | fully connected | 32 | 102,432 |
| fc2 (output) | fully connected | 1 (logit) | 33 |
| **Total** | | | **116,801** |

4. **Training** — CPU only, Adam (learning rate 0.001), batch size 32, up to 12 epochs,
   `BCEWithLogitsLoss` weighted with `pos_weight = 3` (= 1,200 / 400), early stopping with a patience
   of 3 epochs on the validation loss. All 12 epochs ran; the best model is from **epoch 11**
   (validation loss 0.203), with the training loss dropping from 0.816 to 0.170;
5. **Evaluation** — on the test set only: sigmoid probability ≥ 0.5 → "ship"; accuracy, precision,
   recall, F1 and the confusion matrix are computed with scikit-learn.

## Reproducing the results

```bash
pip install torch datasets scikit-learn matplotlib numpy
```

Open the notebook and run all cells top to bottom: the dataset is downloaded automatically from the
Hugging Face Hub, and the fixed seeds (40) reproduce the same split, training and evaluation.
No GPU is required — the full run takes a few minutes on a regular laptop CPU.

## Limitations and future work

- **Random split**: patches cut from the same satellite scene can end up in different sets, so the
  scores probably overestimate the ability to handle brand-new scenes; a split *by scene* would be
  more reliable;
- the study uses **1,600 of the 4,000** images available in the dataset;
