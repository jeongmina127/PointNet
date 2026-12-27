# PointNet experiment report

## Motivation

I came to PointNet after studying 2D computer vision. Point clouds offered a way to study spatial structure directly. Reading the paper and implementing the classifier in PyTorch helped me connect the mathematical design to the training pipeline. I chose ModelNet10 to keep the work manageable on my laptop.

## Model design

PointNet applies shared operations to each point and uses global max pooling to aggregate features. This makes the aggregation insensitive to point order. The input T-Net predicts a 3×3 transformation and the feature T-Net predicts a 64×64 transformation. These learned transformations can improve robustness to geometric variation without guaranteeing rotation invariance.

The objective combines cross-entropy with the feature-transform penalty `λ ||I − AAᵀ||²_F`. The penalty encourages the feature transformation matrix to remain close to orthogonal.

## Dataset and evaluation

Each mesh is sampled into 1,024 points and normalized to unit radius after centering. Training uses z-axis rotation and Gaussian noise. Evaluation uses a fixed surface-sampling seed.

The custom class-wise split contains 3,915 training, 241 validation and 743 test examples. It was constructed by combining the original ModelNet10 train and test files. A SHA-256 comparison found one identical file across custom train and test, labeled `night_stand/night_stand_0223.off` in train and `dresser/dresser_0025.off` in test. This limits test independence and prevents direct comparison with official benchmark scores.

![Original split](../figures/original_split.png)

![Custom split](../figures/custom_split.png)

The saved checkpoint in `run_20261115_090730_424159` was evaluated using the current preprocessing. It classified 701 of 743 test objects correctly (94.35%). The highest validation accuracy recorded in that run's TensorBoard log was 95.85%. The separate root-level CSV has a higher peak, but its association with this checkpoint is unverified.

![Test confusion matrix](../figures/confusion_matrix.png)

![Accuracy curves](../figures/accuracy_curve.png)

![Loss curves](../figures/loss_curve.png)

## Debugging augmentation

An early training configuration used Gaussian noise with standard deviation 0.2 instead of the intended 0.02. This was a tenfold increase in standard deviation and could substantially distort normalized shapes. My original notes describe improved training after correcting the setting. The available records do not isolate the effect from all other training changes.

## Regularization experiments

I explored weights of 0.001 and 0.01 for the feature-transform penalty. My notes describe some classes performing better with 0.01. The records available here do not establish a matched-seed, controlled comparison, so they cannot establish a generally optimal weight.

For a stronger comparison, hold the data split and training settings fixed, repeat across seeds, select the weight on validation data and reserve the test set for final evaluation.

## Next steps

- Deduplicate meshes before splitting and preserve the official test split for benchmark comparisons.
- Save the configuration, seed and metrics alongside every checkpoint.
- Extend the implementation to point cloud segmentation after the classification evaluation is reproducible.
