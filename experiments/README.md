# Experiments & Results

This directory contains advanced training experiments, augmentation strategies, and performance results.

## 📁 Directory Structure

```
experiments/
├── EXPERIMENTS.md          # Detailed documentation of all experiments
├── results/                # Training curves and result visualizations
│   ├── loss_curves.png
│   ├── vanilla_loss_curves.png
│   ├── DeTr_with_data_aug_.png
│   ├── after_focal_loss_fine_tuning.png
│   ├── mixed_full.jpg
│   └── mixed_50_50.jpg
└── stitchers/              # Data augmentation scripts
    ├── pcb_stitcher_full_img.py
    └── pcb_half_stitcher.py
```

## 🎯 Quick Results Summary

Method | mAP@0.5 | mAP@0.5:0.95 | Epochs |
|--------|---------|--------------|--------|
| Vanilla DETR | 79.4% | 41.0% | 50 |
| + Data Augmentation | 81.9% | 43.3% | 50 |
| + Focal Loss Fine-tuning |84.9 %| Best 44.9%| 70 |

## 🔄 Augmentation Strategies

### Half Stitcher (Recommended) ⭐
- **File**: `stitchers/pcb_half_stitcher.py`
- **Strategy**: Combines left half of one PCB with right half of another
- **Benefits**: Maximum diversity, prevents overfitting
- **Result**: `results/mixed_50_50.jpg`

### Full Stitcher
- **File**: `stitchers/pcb_stitcher_full_img.py`
- **Strategy**: Places two complete PCBs side-by-side
- **Benefits**: Larger scenes, more defects per image
- **Result**: `results/mixed_full.jpg`

## 📊 Training Curves

All training curves show the progression of:
- Total Loss
- Classification Loss (CE)
- BBox Regression Loss (L1)

Compare the curves to see the impact of each strategy.

## 🚀 Running Experiments

See [EXPERIMENTS.md](EXPERIMENTS.md) for detailed instructions on:
- Generating augmented datasets
- Training with different strategies
- Fine-tuning with Focal Loss
- Evaluating results

## 💾 Augmented Dataset

The augmented dataset is available on Kaggle for easy access and reproducibility.

## 📈 Results Visualization

### Training Progress
- Blue line: Training loss
- Red line: Validation loss

Lower and more stable validation loss indicates better generalization.

### Augmentation Examples
Visual examples show how stitching creates diverse training samples while preserving annotations.
