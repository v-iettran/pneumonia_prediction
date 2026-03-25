# Pneumonia Detection from Chest X-Ray Images: A Multi-Approach Deep Learning Study

**Author:** Viet Tran   
**Dataset:** Chest X-Ray Images (Pneumonia) — Kermany et al., Kaggle  

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Dataset](#2-dataset)
3. [Experimental Setup](#3-experimental-setup)
4. [Approach 1: Simple CNN](#4-approach-1-simple-cnn)
5. [Approach 2: Transfer Learning with DenseNet-121 + MLP](#5-approach-2-transfer-learning-with-densenet-121--mlp)
6. [Approach 3: Classical Machine Learning on Deep Features](#6-approach-3-classical-machine-learning-on-deep-features)
7. [Approach 4: Dual Backbone with Attention Fusion](#7-approach-4-dual-backbone-with-attention-fusion)
8. [Comparative Results](#8-comparative-results)
9. [Discussion](#9-discussion)
10. [Conclusion](#10-conclusion)
11. [References](#11-references)

---

## 1. Introduction

Pneumonia remains a leading cause of morbidity and mortality worldwide, particularly among children and the elderly. Timely and accurate diagnosis is essential for effective clinical intervention, yet conventional radiological review is resource-intensive and dependent on specialist availability. Automated computer-aided detection (CAD) systems powered by deep learning offer a compelling pathway toward faster, more consistent interpretation of chest X-ray images.

This project investigates four progressively sophisticated approaches to binary pneumonia classification — Normal versus Pneumonia — using the publicly available Kermany chest X-ray dataset. The study spans classic convolutional neural networks, transfer learning, classical machine learning on deep features, and a novel dual-backbone architecture with an attention-based fusion mechanism. By systematically comparing these strategies, the project aims to quantify the contribution of architectural complexity, pre-trained representations, and attention mechanisms to diagnostic performance.

---

## 2. Dataset

### 2.1 Source and Structure

The dataset originates from the Guangzhou Women and Children's Medical Center and is distributed publicly on Kaggle (Kermany et al., 2018). It contains JPEG chest X-ray images from paediatric patients, labelled as either NORMAL or PNEUMONIA. The raw dataset is pre-partitioned into `train/`, `val/`, and `test/` directories; however, given that the provided validation split contains only 16 images — too small for reliable monitoring — the training and validation directories were merged and re-split programmatically.

The final data partition was created with a stratified 90/10 train–validation split using a fixed random seed (42), yielding **4,709 training images** and **524 validation images**. The standard test split was kept entirely separate and untouched during all training and hyperparameter decisions. All experiments share the same data splits for a fair comparison.

### 2.2 Class Distribution and Imbalance

The dataset exhibits a substantial class imbalance typical of medical imaging collections: the PNEUMONIA class considerably outnumbers the NORMAL class in the training set (approximately 3,875 pneumonia versus 1,341 normal in the original training folder). This skew risks models that maximise accuracy by biasing predictions toward the majority class, producing inflated recall for pneumonia at the expense of specificity.

Two complementary strategies were applied to counteract this imbalance throughout all deep learning approaches. First, a `WeightedRandomSampler` was used on the training `DataLoader` so that each class is sampled with equal expected frequency per epoch. Second, the cross-entropy loss function was instantiated with per-class weights computed as \( w_c = \frac{n}{k \cdot \text{count}_c} \), where \( n \) is total samples, \( k \) is the number of classes, and \( \text{count}_c \) is the sample count for class \( c \). For classical machine learning approaches, equivalent handling was achieved via `class_weight='balanced'` in SVM and Random Forest.

![Class Distribution](exports/figures/class_distribution.png)

### 2.3 Preprocessing Pipelines

All images are resized to **224 × 224 pixels** prior to any further transformation, ensuring a consistent spatial input resolution across all approaches. Two preprocessing pipelines were maintained throughout the project, differentiated by channel count.

The **single-channel pipeline** (used for Approach 1) converts images to grayscale with a single output channel and normalises pixel values to the range \([-1, 1]\) using mean = 0.5 and standard deviation = 0.5. The **three-channel pipeline** (used for Approaches 2, 3, and 4) retains three channels but converts to grayscale with three output channels so that ImageNet-pretrained models, which expect RGB input, receive appropriately formatted tensors. ImageNet normalisation statistics (mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]) are applied.

Training augmentation for both pipelines includes a random horizontal flip (p = 0.5), random rotation up to 12°, and random affine transformations with translation up to 8% and scale variation between 0.88× and 1.12×. The test-time pipeline applies a lighter horizontal flip and rotation (up to 8°) to introduce mild test-time augmentation. Validation and feature extraction pipelines use only resizing and normalisation without any geometric randomness, ensuring reproducible validation metrics.

---

## 3. Experimental Setup

All experiments were executed using PyTorch on the available compute device (`cuda` if available, otherwise `cpu`). During the runs captured in this report, training was performed on CPU with 6 `DataLoader` worker processes. All random seeds were fixed to 42 for reproducibility. Batch sizes of 32 were used across all deep learning experiments.

Model selection across epochs follows a best-checkpoint strategy: the training loop continuously tracks the epoch with the lowest validation loss and restores that model state at the conclusion of training. There is no fixed early stopping patience; the best checkpoint is simply selected in hindsight at the end of all scheduled epochs.

The evaluation metric suite is centred on the PNEUMONIA class as the positive label (label = 1), computing accuracy, precision, recall, and F1 score via scikit-learn. Given the clinical context — where missing a pneumonia case (false negative) carries greater risk than a false alarm — recall is treated as a particularly important indicator alongside F1 score.

---

## 4. Approach 1: Simple CNN

### 4.1 Architecture

Approach 1 establishes a straightforward baseline using a custom convolutional neural network trained from scratch on single-channel X-ray images. The architecture, named `SimpleCNN`, consists of two convolutional blocks followed by a fully connected classifier.

The first convolutional block applies 32 filters of size 3 × 3 with padding 1, followed by ReLU activation and 2 × 2 max pooling, which halves the spatial dimensions from 224 to 112. The second block applies 64 filters of the same kernel configuration, again followed by ReLU and max pooling, reducing the spatial dimensions to 56 × 56. The resulting feature maps are flattened to a 200,704-dimensional vector (64 × 56 × 56), then passed through a fully connected layer (200,704 → 128) with ReLU activation, a Dropout layer (p = 0.3) for regularisation, and a final linear layer (128 → 2) that produces logits for the two classes.

### 4.2 Training

The network was trained for **10 epochs** using the Adam optimiser with a learning rate of **1 × 10⁻³**. Class-weighted cross-entropy loss was applied to address label imbalance, alongside the weighted random sampler on the training loader.

### 4.3 Results

Despite its architectural simplicity, the Simple CNN achieves competitive performance on the test set, demonstrating that even a shallow network can capture meaningful radiological patterns from chest X-rays when trained with appropriate imbalance handling.

| Metric | Score |
|--------|-------|
| Accuracy | 86.22% |
| Precision | 84.86% |
| Recall | 94.87% |
| **F1 Score** | **89.59%** |

![Confusion Matrix – Approach 1](exports/figures/cm_approach_1___simple_cnn.png)

The relatively high recall (94.87%) indicates the model is effective at identifying pneumonia cases, though its precision is slightly lower, reflecting a tendency toward false positives. This is a clinically acceptable trade-off in a screening context.

---

## 5. Approach 2: Transfer Learning with DenseNet-121 + MLP

### 5.1 Architecture

Approach 2 leverages the representational power of DenseNet-121, a densely connected convolutional network pre-trained on ImageNet, as a frozen feature extractor. DenseNet-121 is well suited to this domain: its dense connectivity pattern promotes feature reuse and gradient flow, and its features have been shown to transfer effectively to chest X-ray analysis tasks in prior literature.

The DenseNet-121 backbone's convolutional `features` block is loaded with ImageNet weights and its parameters are entirely frozen. The original classification head is replaced with a trainable MLP head comprising a linear layer (1024 → 512), Batch Normalisation, ReLU activation, Dropout (p = 0.3), and a final linear layer (512 → 2). Only the MLP head parameters are updated during training.

### 5.2 Training

The model was trained for **10 epochs** using Adam with a learning rate of **1 × 10⁻³**, applied exclusively to the classifier head parameters. The same class-weighted loss and weighted sampler were used as in Approach 1, but with the three-channel preprocessing pipeline and ImageNet normalisation.

### 5.3 Results

Transfer learning from DenseNet-121 delivers the best overall performance across all four approaches, achieving the highest F1 score on the test set.

| Metric | Score |
|--------|-------|
| Accuracy | 87.02% |
| Precision | 85.52% |
| Recall | 95.38% |
| **F1 Score** | **90.18%** |

![Confusion Matrix – Approach 2](exports/figures/cm_approach_2___transfer___mlp.png)

The improvement over Approach 1 — despite the backbone being entirely frozen — confirms that pre-trained ImageNet representations provide a strong prior for discriminating between normal and pathological lung structures, even without domain-specific fine-tuning.

---

## 6. Approach 3: Classical Machine Learning on Deep Features

### 6.1 Feature Extraction

Rather than training an end-to-end neural classifier, Approach 3 uses DenseNet-121 as a fixed feature encoder and applies classical supervised learning algorithms to the resulting embedding vectors. The DenseNet-121 `features` block (frozen, eval mode) is combined with an `AdaptiveAvgPool2d(1)` global average pooling layer to produce a **1,024-dimensional feature vector** per image. Crucially, no augmentation is applied during feature extraction; clean (non-augmented) transforms are used for train, validation, and test loaders to ensure consistent and deterministic feature representations.

### 6.2 Classifiers and Hyperparameters

Four classifiers were trained on the extracted features:

**Support Vector Machine (SVM):** A radial basis function (RBF) kernel SVM with regularisation parameter C = 1.0 and `class_weight='balanced'`. SVMs are known to work well in high-dimensional feature spaces and benefit from a strong margin-based objective.

**Random Forest (RF):** An ensemble of 400 decision trees with `class_weight='balanced'` and all available CPU cores. Random forests provide inherent handling of non-linear feature interactions and are robust to feature scaling.

**LightGBM (LGBM):** A gradient-boosted tree model with 400 estimators, learning rate 0.05, and 31 leaves per tree. LightGBM's histogram-based algorithm enables efficient training on the 1,024-dimensional feature space.

**XGBoost (XGB):** A gradient-boosted model with 400 estimators, learning rate 0.05, maximum tree depth of 5, and binary logistic objective. XGB and LGBM are generally competitive with one another on tabular feature data.

### 6.3 Results

| Approach | Accuracy | Precision | Recall | F1 Score |
|----------|----------|-----------|--------|----------|
| Approach 3 – SVM | 76.44% | 72.88% | 99.23% | 84.04% |
| Approach 3 – LGBM | 75.64% | 72.28% | 98.97% | 83.55% |
| Approach 3 – XGB | 75.64% | 72.37% | 98.72% | 83.51% |
| Approach 3 – RF | 65.87% | 64.73% | 99.74% | 78.51% |

All four classical models achieve extremely high recall (above 98%), indicating that almost no pneumonia cases are missed. However, this comes at the cost of precision: the classifiers produce many false positives, classifying a large fraction of normal cases as pneumonia. Accuracy and F1 scores are meaningfully lower than in the deep learning approaches, suggesting that linear and tree-based decision boundaries operating on pooled DenseNet features cannot fully exploit the discriminative structure necessary to maintain specificity.

Among the four classifiers, SVM achieves the best F1 score (84.04%), followed closely by LGBM and XGB. Random Forest performs worst in terms of accuracy and F1, attributable to its high variance and the tendency of independently grown trees to overfit to the majority-class feature clusters.

| | | | |
|--|--|--|--|
| ![Confusion Matrix – Approach 3 SVM](exports/figures/cm_approach_3___svm.png) | ![Confusion Matrix – Approach 3 LGBM](exports/figures/cm_approach_3___lgbm.png) | ![Confusion Matrix – Approach 3 XGB](exports/figures/cm_approach_3___xgb.png) | ![Confusion Matrix – Approach 3 RF](exports/figures/cm_approach_3___rf.png)

----

## 7. Approach 4: Dual Backbone with Attention Fusion

### 7.1 Motivation and Design Philosophy

Approach 4 is inspired by recent findings in attention-based dual-backbone architectures for pneumonia detection. An et al. (2024) demonstrated that fusing complementary feature representations from two pre-trained networks — EfficientNet-B0 and DenseNet-121 — using attention mechanisms yields substantial gains in accuracy and precision over single-backbone models [1]. Their architecture, which combines multi-head attention at the feature extraction stage with channel-attention fusion and dynamic pooling, achieved an F1 score of 96.06% on the same Kermany dataset.

Following this design philosophy, Approach 4 implements a dual-backbone model combining **DenseNet-121** and **EfficientNet-B0**, each pre-trained on ImageNet and used as frozen feature extractors in the first training stage. The two backbones are complementary: DenseNet-121's dense connectivity promotes fine-grained feature reuse while EfficientNet-B0's compound-scaled architecture efficiently captures features at multiple scales.

### 7.2 Architecture

The pipeline processes each input image through both backbones in parallel. After the feature extraction stage, `AdaptiveAvgPool2d(1)` is applied to each backbone's output, yielding a **1,024-dimensional** vector from DenseNet-121 and a **1,280-dimensional** vector from EfficientNet-B0.

Each branch then passes through a **Multi-Head Self-Attention** module. Implemented with `nn.MultiheadAttention(embed_dim=d, num_heads=4, dropout=0.1)`, the module treats each feature vector as a single-token sequence (via `unsqueeze(1)`), applies scaled dot-product self-attention, and returns a refined representation. A residual connection and Layer Normalisation are applied around the attention block to stabilise learning.

The two attended representations are fused by a **Channel Attention Fusion** module (`fused_dim=512`). Both branch vectors are first projected to the shared 512-dimensional space via learned linear layers. Two sigmoid-gated attention weights are computed from the projected representations, producing a weighted element-wise combination: \( F_{\text{fused}} = w_a \cdot P_a + w_b \cdot P_b \), followed by Layer Normalisation. This mechanism allows the model to dynamically emphasise the more informative branch on a per-sample, per-channel basis — analogous to the channel-attention feature fusion described in An et al. (2024) [1].

The fused representation is passed to a classifier head: `Linear(512 → 256)` → Batch Normalisation → ReLU → `Dropout(0.3)` → `Linear(256 → 2)`.

### 7.3 Two-Stage Training

Training proceeds in two stages to prevent the randomly initialised attention and fusion modules from disrupting the pre-trained backbone weights.

**Stage 1 (5 epochs):** Both backbone feature extractors are frozen. Only the attention modules, the channel fusion module, and the classifier head are trained with Adam at a learning rate of **1 × 10⁻³**.

**Stage 2 (3 epochs):** The final layers of each backbone are selectively unfrozen — specifically, `denseblock4` of DenseNet-121 and the last three blocks of EfficientNet-B0's feature extractor. A parameter group strategy is applied: the unfrozen backbone parameters are trained at a reduced learning rate of **1 × 10⁻⁵** to preserve pre-trained weights, while the attention and classifier components continue at **1 × 10⁻³**.

This staged approach, with differential learning rates, mirrors the fine-tuning strategy commonly used in transfer learning to avoid catastrophic forgetting of the pre-trained representations.

### 7.4 Results

| Metric | Score |
|--------|-------|
| Accuracy | 86.06% |
| Precision | 82.72% |
| Recall | 98.21% |
| **F1 Score** | **89.80%** |

![Confusion Matrix – Approach 4](exports/figures/cm_approach_4___dual_backbone___attention_fusion.png)

Approach 4 achieves the highest recall of all four approaches (98.21%), indicating that the dual-backbone architecture with attention fusion is exceptionally sensitive to pneumonia cases. Precision is somewhat lower than Approach 2, which accounts for its marginally lower F1 score (89.80% versus 90.18%). The two-stage fine-tuning contributes to this balance by allowing the model to refine backbone features for the specific distributional characteristics of chest X-rays.

---

## 8. Comparative Results

### 8.1 Test Set Performance Summary

The table below consolidates test-set performance across all approaches, sorted by F1 score in descending order.

| Approach | Accuracy | Precision | Recall | F1 Score |
|----------|----------|-----------|--------|----------|
| **Approach 2 – Transfer + MLP** | **87.02%** | **85.52%** | 95.38% | **90.18%** |
| Approach 4 – Dual Backbone + Attention Fusion | 86.06% | 82.72% | **98.21%** | 89.80% |
| Approach 1 – Simple CNN | 86.22% | 84.86% | 94.87% | 89.59% |
| Approach 3 – SVM | 76.44% | 72.88% | 99.23% | 84.04% |
| Approach 3 – LGBM | 75.64% | 72.28% | 98.97% | 83.55% |
| Approach 3 – XGB | 75.64% | 72.37% | 98.72% | 83.51% |
| Approach 3 – RF | 65.87% | 64.73% | 99.74% | 78.51% |

### 8.2 F1 Score Comparison

![F1 Comparison Across Approaches](exports/figures/test_f1_comparison.png)

### 8.3 Recall vs Precision Trade-off

A clear pattern emerges across the four approach families. Deep learning approaches (1, 2, and 4) maintain a balanced trade-off between precision and recall, achieving F1 scores in the 89–90% range. Classical machine learning approaches (Approach 3) are characterised by near-perfect recall but substantially reduced precision: every classical model predicts PNEUMONIA for the vast majority of images, resulting in a high true positive rate but a large number of false positives among normal cases. This recall-dominated behaviour likely reflects the SVM, LGBM, XGB, and RF decision boundaries operating on globally averaged feature vectors, which struggle to separate the overlapping class distributions at the feature level.

---

## 9. Discussion

### 9.1 Deep Learning vs. Classical Machine Learning

The most striking finding of this study is that classical machine learning methods applied to DenseNet-121 features do not match deep learning end-to-end classifiers despite using the same backbone for feature extraction. The SVM and tree-based models consistently achieve recall values above 98% — even outperforming all deep learning approaches in this regard — but at the cost of dramatically reduced precision (72–73%). The F1 gap between the best classical model (SVM at 84.04%) and the worst deep learning model (Approach 1 at 89.59%) is approximately 5.5 percentage points.

This disparity is primarily attributable to the loss of spatial information inherent in global average pooling. While 1,024-dimensional pooled vectors encode global semantic content about what features are present in the image, they discard spatial arrangement information about where those features appear. For pneumonia detection, location matters: infiltrates and opacifications occur in specific lung regions, and their spatial distribution relative to cardiac borders and lung margins carries diagnostic signal. A fully connected head trained end-to-end can leverage the spatial structure retained in the convolutional maps, whereas a classical classifier operating on a pooled vector cannot.

### 9.2 The Value of Transfer Learning

Comparing Approach 1 (Simple CNN, trained from scratch) with Approach 2 (DenseNet-121 backbone, frozen) is instructive. Despite having access to far more parameters and being trained from scratch, the Simple CNN achieves an F1 score only fractionally lower than Approach 2 (89.59% vs. 90.18%). This suggests that the dataset is large enough for a compact CNN to learn reasonable representations, but that pre-trained ImageNet features still provide a marginal but consistent advantage, particularly in terms of accuracy (87.02% vs. 86.22%).

The efficiency of Approach 2 is also noteworthy. Training only the MLP head — a fraction of the total parameters — means convergence is faster and more stable than training Approach 1 end-to-end, with fewer risks of overfitting. In resource-constrained settings, a frozen DenseNet-121 backbone with a lightweight head represents an appealing trade-off.

### 9.3 Dual Backbone and Attention Mechanism

Approach 4's architecture is more complex than Approaches 1 and 2, yet its final F1 score is slightly below that of the simpler transfer learning approach. There are several explanations for this outcome. First, the training budget is constrained: Stage 1 runs for only 5 epochs and Stage 2 for 3 epochs, giving the model limited time to fully adapt the EfficientNet-B0 and DenseNet-121 representations to the pneumonia domain. Second, the untrained attention and fusion components introduce additional variance at the early stages of training, potentially destabilising the optimisation landscape.

Despite this, Approach 4 achieves the highest recall (98.21%) of all deep learning approaches, which is clinically significant. In a real screening pipeline, maximising sensitivity — at the cost of some additional false positives — is often the preferred operating point. The attention fusion mechanism is effective at ensuring that pneumonia signatures are not missed, consistent with the findings of An et al. (2024) [1], who found that multi-head attention and channel-based feature fusion significantly improved recall and AUC in a comparable dual-backbone setup. However, the precision penalty observed here suggests that additional training epochs, lower regularisation in the later fine-tuning stage, or a larger fused dimension may be beneficial.

### 9.4 Clinical Implications

In a clinical screening context, the ranking of approaches would differ from a purely F1-based ranking. Approach 4, with its near-perfect recall of 98.21%, would be most appropriate as a first-pass screening tool where missing a pneumonia case is the primary risk to be minimised. Approach 2, with the best F1 score and the highest precision among the deep learning approaches, would be better suited for a second-read system where false positive reduction is equally valued.

All approaches fall short of the 96.06% F1 score reported by An et al. (2024) [1], which employed both deeper training (5 epochs with hyperparameter-optimised settings and a warm-up learning rate) and a more sophisticated attention ensemble architecture. Reaching that performance level would likely require longer training, additional augmentation strategies such as histogram equalisation, and systematic hyperparameter tuning via frameworks such as Optuna.

### 9.5 Limitations

Several limitations constrain the conclusions of this study. The training and evaluation are conducted on a single dataset from a single clinical source, which limits generalisability to X-rays acquired under different imaging protocols or in different patient populations. The train–validation split uses a fixed seed, and no cross-validation is performed, meaning the reported validation metrics may be sensitive to the particular split. Training was performed on CPU, restricting the number of epochs and the size of architectures that could be explored within a reasonable time budget. Finally, only binary classification (Normal vs. Pneumonia) is considered; distinguishing between bacterial and viral pneumonia subtypes would be a more clinically nuanced task.

---

## 10. Conclusion

This project systematically evaluated four families of approaches to automated pneumonia detection from chest X-ray images. The findings demonstrate that even simple deep learning architectures trained from scratch can achieve competitive diagnostic performance when class imbalance is explicitly addressed. Transfer learning from DenseNet-121, with a frozen backbone and a trainable MLP head, delivers the best overall F1 score (90.18%) with a favourable precision–recall balance. The dual-backbone attention fusion architecture achieves the highest recall (98.21%), making it the most conservative screening approach, though its potential is not fully realised within the current training budget.

Classical machine learning approaches, while simple to implement, cannot match end-to-end deep learning in terms of the precision–recall trade-off when applied to globally pooled features: they consistently err on the side of sensitivity, producing high recall but low precision.

Future work should explore longer fine-tuning schedules for Approach 4, systematic hyperparameter optimisation, domain-specific augmentation (such as contrast-limited adaptive histogram equalisation, CLAHE), and multi-site validation. Attention visualisation via Gradient-weighted Class Activation Mapping (GradCAM) would also provide valuable interpretability evidence for clinical adoption.

---

## 11. References

[1] An, Q., Chen, W., & Shao, W. (2024). A Deep Convolutional Neural Network for Pneumonia Detection in X-ray Images with Attention Ensemble. *Diagnostics*, 14(4), 390. https://pmc.ncbi.nlm.nih.gov/articles/PMC10887593/

[2] Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*, 172(5), 1122–1131.

[3] Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). Densely Connected Convolutional Networks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 4700–4708).

[4] Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114).

---

*Report generated from `pneumonia_model_training.ipynb`. All metrics are computed on the held-out test set. Figures are saved under `exports/figures/`.*
