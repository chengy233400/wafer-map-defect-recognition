# wafer-map-defect-recognition
page-code

# Coordinate Attention Guides Geometric and Morphological Feature
# Fusion for Wafer Map Defect Pattern Recognition

Official implementation of the paper submitted to the *Journal of
Electronic Imaging*.

Copyright Notice: This code is provided solely for the purpose of peer review and reproducibility verification by the editors and reviewers of the Journal of Electronic Imaging. No license is granted for any other use, modification, or distribution without explicit permission from the copyright holder.

Failed-die clusters of different defect classes can be similar in shape.
This work shows that **where** a cluster sits on the wafer is as
informative as **what** it looks like, and fuses the two cues.

---

## Method overview

The pipeline has three parts: label cleaning, a geometry–morphology
tokenizer, and a coordinate-attention backbone.

### 1. Label cleaning (confident learning)
Out-of-fold predictions from 5-fold stratified cross-validation are used
to flag suspect labels via class-specific thresholds, a minimum
probability, and a probability margin. The removal fraction is capped at
0.08. Cleaning runs **before** the train/test split, so the split is made
on cleaned data only.

### 2. Seven-channel CGM representation
Each wafer map is resized to 224 × 224 and encoded into seven channels on
a common pixel grid:

| Ch. | Content |
|-----|---------|
| 1–3 | blank / pass / fail state channels |
| 4   | normalized radial distance from wafer center |
| 5   | cosine of azimuth |
| 6   | sine of azimuth |
| 7   | ring-level failure density (16 radial bins) |

Cosine/sine encoding keeps the azimuth continuous across the ±π boundary.

### 3. CACGM tokenizer
The failure channel is passed through a morphological gradient
(dilation − erosion, 3 × 3), concatenated with the seven CGM channels
(8 in total), fused by two convolutional layers (8 → 32, then a grouped
32 → 32), recalibrated by coordinate attention, and mapped to three
channels. A residual branch projects the three state channels and is
added to the output.

### 4. Backbone
ResNeXt-50-32x4d with scaled residual coordinate attention after the
third and fourth stages (learnable scale initialized to 0.10). Global
average pooling followed by a 2048 → 512 → 8 classification head.

### 5. Training
Label-smoothed cross-entropy, class-inverse-frequency weighted sampling,
AdamW, EMA weights, and eight-view test-time augmentation (TTA-8).


---

## Dataset

Experiments use **WM-811K** (811,457 wafer maps; 172,950 labeled).
Only the eight defect classes are used: Center, Donut, Edge-Loc,
Edge-Ring, Loc, Near-full, Random, Scratch.

Download from Kaggle:https://www.kaggle.com/code/loozin/wm-811k-wafermap/
