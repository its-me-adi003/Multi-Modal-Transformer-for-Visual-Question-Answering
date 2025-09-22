# Multi-Modal VQA on CLEVR

This repository contains an implementation of a multi-modal Transformer model for Visual Question Answering (VQA) on the CLELR dataset.

**Authors**:
* Aditya Sahu (2022CS11113)
* Umesh Kumar (2022CS11115)

## Model Architecture

The model is composed of four main parts:
* **Image Encoder**: A frozen, pretrained ResNet-101 extracts visual features.
* **Text Encoder**: A 6-layer Transformer Encoder processes the tokenized question text.
* **Feature Fusion**: A cross-attention module integrates image and text features, using the text's `[CLS]` token embedding as the query.
* **Classifier**: A two-layer MLP maps the fused representation to answer logits.

## Experiments and Results

Several experiments were conducted on the CLEVR-A dataset to improve performance. The key results are summarized below.

| Experiment | Test-A Accuracy | Test-A F1-Score (Weighted) |
| :--- | :---: | :---: |
| 1. Baseline (Frozen ResNet-101) | 71.31% | 70.95% |
| 2. Fine-Tuned ResNet-101 | 78.55% | 78.47% |
| 3. Initialized with BERT Embeddings | **80.06%** | **80.13%** |

## Transfer Task on CLEVR-B

The best-performing model was evaluated on the CLEVR-B test set without any fine-tuning to test generalization. The significant domain shift, particularly in object color distributions, resulted in a performance drop.

* **Test-B Accuracy**: 67.91%


