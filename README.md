# PointNet from Scratch

**3D point cloud classification with PyTorch**

An educational implementation of PointNet for ModelNet10. Built from the paper to explore point-set feature learning, transformation networks, and the effect of preprocessing on classification.

`Python` · `PyTorch` · `NumPy` · `Trimesh` · `ModelNet10`

## Results

| Metric | Result |
| --- | --- |
| Best logged validation accuracy | 95.85% |
| Test accuracy | **94.35% (701 / 743)** |
| Input | 1,024 points, 10 classes |

![Test confusion matrix](figures/confusion_matrix.png)

The test score was recalculated from the saved checkpoint on a custom split. The original ModelNet10 train and test sets were combined before splitting, and one byte-identical mesh was found across custom train and test. This score is not an official benchmark result.

## Approach

- Sample and normalize points from CAD meshes.
- Extract pointwise features with shared convolutions and input/feature T-Nets.
- Aggregate features with global max pooling and classify with an MLP.

## What I learned

An early Gaussian noise setting used 0.2 instead of 0.02. Correcting it improved training in my experiments. I also explored feature regularization weights of 0.001 and 0.01. See the [experiment report](docs/experiment_report.md) for context and limitations.

## Run locally

Install PyTorch, torchvision, NumPy, Trimesh, pandas, matplotlib, scikit-learn, tqdm, TensorBoard and early-stopping-pytorch. Obtain ModelNet10 separately and prepare the `<root>/<class>/{train,val,test}/*.off` directory structure.

Update `PATH` in `train.py` and `DATA_PATH` in `test.py` for your machine. To evaluate, set `RUN_ID` to an existing result folder name and match `LOSS_WEIGHT` to the training configuration.

```bash
python train.py
python test.py
```

## Reference

Qi et al., [PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation](https://arxiv.org/abs/1612.00593), CVPR 2017.
