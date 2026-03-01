# Training Pipeline Guide

A visual guide to the complete training workflow from data preparation to deployment.

## 🎯 Complete Training Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                     1. DATA PREPARATION                          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │  Original PCB   │
                    │    Dataset      │
                    └────────┬────────┘
                             │
                 ┌───────────┴───────────┐
                 │                       │
                 ▼                       ▼
    ┌────────────────────┐    ┌────────────────────┐
    │  Data Augmentation │    │  Use as-is for     │
    │  (Half Stitching)  │    │  baseline training │
    └────────┬───────────┘    └────────┬───────────┘
             │                          │
             └──────────┬───────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│                  2. STAGE 1: BASE TRAINING                       │
│                                                                  │
│  • Epochs: 1-50                                                 │
│  • Loss: Standard DETR Loss (CE + BBox + GIoU)                 │
│  • LR: 1e-5 (backbone), 1e-4 (transformer)                     │
│  • Augmentation: Flip, Brightness, Blur, Noise                 │
│  • Early stopping: Patience 10                                  │
│                                                                  │
│  Expected: mAP@0.5 = 82-85%                                     │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │   Best Model    │
                    │  (epoch ~50)    │
                    └────────┬────────┘
                             │
┌─────────────────────────────────────────────────────────────────┐
│            3. STAGE 2: FOCAL LOSS FINE-TUNING (Optional)        │
│                                                                  │
│  • Epochs: 51-70                                                │
│  • Loss: Focal Loss weighted (α=0.25, γ=2.0)                   │
│  • LR: 1e-6 (backbone), 1e-5 (transformer) [10x reduced]       │
│  • Focus: Hard examples, rare classes                           │
│  • Early stopping: Patience 10                                  │
│                                                                  │
│  Expected: Additional 1-2% improvement on rare classes          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │   Final Model   │
                    │   (best.pt)     │
                    └────────┬────────┘
                             │
┌─────────────────────────────────────────────────────────────────┐
│                    4. EVALUATION & DEPLOYMENT                    │
│                                                                  │
│  • Test set evaluation                                          │
│  • Per-class AP analysis                                        │
│  • Confidence threshold tuning                                  │
│  • Inference speed benchmarking                                 │
│  • Production deployment                                        │
└─────────────────────────────────────────────────────────────────┘
```

## 📊 Expected Results Timeline

### Epoch 1-10
- Rapid loss decrease
- Train: 5.0 → 1.5
- Val: 3.0 → 1.2
- Model learns basic features

### Epoch 10-30
- Steady improvement
- Train: 1.5 → 0.8
- Val: 1.2 → 0.8
- Model learns defect patterns

### Epoch 30-50
- Convergence
- Train: 0.8 → 0.6
- Val: 0.8 → 0.6
- Fine-tuning details

### Epoch 51-70 (Focal Loss)
- Refinement
- Train: 0.6 → 0.55
- Val: 0.6 → 0.58
- Hard example focus

## 🎨 Data Augmentation Strategy

```
Original Image → Half Stitching → Augmented Image
    [800×800]                        [1600×800]
       │                                 │
       ├─ Left half  ───┐              │
       │                 ├── Combine ──┤
    [Different]          │              │
    Original → Right half┘              │
    [800×800]                           │
                                        ▼
                              Enhanced Training Data
                              (More diverse, prevents overfitting)
```

## 🔄 Training Strategies Comparison

### Strategy 1: Vanilla (Baseline)
```
Data: Original only
Training: 50 epochs
Result: 81.9% mAP@0.5
Time: ~2-3 hours
```

### Strategy 2: With Augmentation ⭐ RECOMMENDED
```
Data: Original + Half-stitched
Training: 50 epochs
Result: 84.9% mAP@0.5 (+3.0%)
Time: ~3-4 hours
```

### Strategy 3: Full Pipeline (Best Results)
```
Data: Original + Half-stitched
Stage 1: 50 epochs (standard loss)
Stage 2: 20 epochs (focal loss)
Result: Best overall performance
Time: ~4-5 hours
```

## 💡 Decision Tree: Which Strategy to Use?

```
Start: Need to train PCB defect detection
│
├─ Do you have time for augmentation?
│  │
│  ├─ Yes → Use Strategy 2 or 3
│  │        ↓
│  │        Are rare classes performing poorly?
│  │        ├─ Yes → Use Strategy 3 (with focal loss)
│  │        └─ No  → Use Strategy 2 (augmentation only)
│  │
│  └─ No  → Use Strategy 1 (baseline)
│           └─ Quick prototype, acceptable 82% mAP
│
└─ What's your primary goal?
   │
   ├─ Maximum accuracy → Strategy 3
   ├─ Fast iteration   → Strategy 1
   └─ Good balance     → Strategy 2
```

## 📈 Monitoring Training

### Key Metrics to Watch

1. **Total Loss**
   - Should decrease smoothly
   - Train/Val gap < 0.2 is good
   - Plateau indicates convergence

2. **Classification Loss (CE)**
   - Most variable component
   - Focal loss reduces this for hard examples

3. **BBox Loss**
   - Should decrease steadily
   - Lower = better localization

4. **Per-Class AP**
   - Monitor weak classes
   - Guide focal loss fine-tuning

### Warning Signs

⚠️ **Overfitting**
- Val loss increasing while train decreases
- Solution: More augmentation, early stopping

⚠️ **Underfitting**
- Both losses plateau high
- Solution: Train longer, increase model capacity

⚠️ **Class Imbalance**
- Some classes much lower AP
- Solution: Focal loss fine-tuning

## 🚀 Quick Start Recipes

### Recipe 1: Fast Prototype (2-3 hours)
```bash
python scripts/train.py --epochs 50 --batch-size 4
```

### Recipe 2: Production Quality (4-5 hours)
```bash
# Step 1: Augment data
python experiments/stitchers/pcb_half_stitcher.py \
    --input data/PCB_DATASET \
    --output data/PCB_AUGMENTED

# Step 2: Train base model
python scripts/train.py \
    --data-root data/PCB_AUGMENTED \
    --epochs 50

# Step 3: Fine-tune (optional)
python scripts/advanced/focal_loss_training.py \
    --checkpoint checkpoints/epoch_050.pt
```

### Recipe 3: Research/Experimentation
```bash
# Try different augmentation ratios
# Test various focal loss parameters
# Compare stitching strategies
# See experiments/EXPERIMENTS.md for details
```

## 📝 Checkpoint Management

```
checkpoints/
├── epoch_010.pt    # Early checkpoint
├── epoch_020.pt    # Mid-training
├── epoch_030.pt    # Late training
├── epoch_050.pt    # Base training complete
├── best_model.pt   # Best validation loss ⭐
└── focal_best.pt   # After focal loss (if used)
```

**Recommendation**: Keep `best_model.pt` for inference, others for analysis.

## 🎓 Tips for Best Results

1. **Always use augmentation** for production models (+3% mAP)
2. **Monitor per-class AP** to identify weak points
3. **Fine-tune with focal loss** if class imbalance present
4. **Use early stopping** to prevent overfitting
5. **Save checkpoints regularly** for failure recovery
6. **Validate on test set** only after final model selection
7. **Tune confidence threshold** based on precision/recall needs

## 📚 Further Reading

- [EXPERIMENTS.md](EXPERIMENTS.md) - Detailed experiment results
- [README.md](../README.md) - Full documentation
- [stitchers/README.md](stitchers/README.md) - Augmentation details
