# ⚠️ Important Notes

## 🎯 Data Augmentation Strategy Used

### Half-Stitching Only ✅

**IMPORTANT**: The final trained model was created using **ONLY the half-stitching augmentation strategy**.

- ✅ **Used**: `pcb_half_stitcher.py` - Combines left/right halves from different PCBs
- ❌ **Not Used**: `pcb_stitcher_full_img.py` - Full image side-by-side (experimental only)

### Why This Matters

1. **Reproducibility**: To reproduce our results (84.9% mAP), use half-stitching only
2. **Dataset Size**: Generated 500 half-stitched images + original dataset
3. **Performance**: Half-stitching proved +3% better than no augmentation
4. **Full Stitching**: Provided for experimentation, but not used in final training

### Training Data Composition

```
Final Training Dataset:
├── Original PCB Images (693 samples)
└── Half-Stitched Augmented Images (300 samples)
    └── Generated using pcb_half_stitcher.py
    
Total: ~993 images for training
```

### Key Training Parameters

- **Augmentation**: Half-stitching + standard augmentations (flip, brightness, blur)
- **Epochs**: 50 (base training)
- **Fine-tuning**: 20 additional epochs with focal loss
- **Result**: 84.9% mAP@0.5

## 📊 Results Attribution

All reported results (84.9% mAP@0.5) are from models trained with:
- Half-stitched augmented dataset
- Standard DETR training (epochs 1-50)
- focal loss fine-tuning (epochs 51-70)

## 🔄 If You Want to Use Full Stitching

The full stitching script is provided for research purposes. To experiment:

```bash
# Generate full-stitched dataset
python experiments/stitchers/pcb_stitcher_full_img.py \
    --input data/PCB_DATASET \
    --output data/PCB_AUGMENTED_FULL \
    --num-samples 500

# Train with it
python scripts/train.py --data-root data/PCB_AUGMENTED_FULL
```

Note: Results may differ from reported performance.

## 🎓 For Kaggle Dataset Users

The augmented dataset is now available on Kaggle:

**Dataset**: [PCB Dataset with Augmentations](https://www.kaggle.com/datasets/nakul8820/pcb-dataset-with-augmentations)

```python
import kagglehub
path = kagglehub.dataset_download("nakul8820/pcb-dataset-with-augmentations")
```

**What's in the Kaggle Dataset**:
- ✅ Original PCB images (693 samples) from [akhatova/pcb-defects](https://www.kaggle.com/datasets/akhatova/pcb-defects)
- ✅ Half-stitched augmented images (300+ samples) in `images/augmented/`
- ✅ Complete Pascal VOC XML annotations
- ✅ Augmentation script in `mixed_sample/pcb_half_stitcher.py`
- ✅ Ready-to-use directory structure

If you're using the Kaggle dataset, you're already using the correct augmentation strategy (half-stitching only).

**Original Dataset**: The augmented dataset is built on top of the excellent [PCB Defects Dataset by akhatova](https://www.kaggle.com/datasets/akhatova/pcb-defects). Please cite both datasets if used in research.

## 📝 Documentation Consistency

Throughout the documentation:
- "Data augmentation" refers to half-stitching unless otherwise specified
- "Augmented dataset" means half-stitched + original images
- Full stitching is always marked as "experimental" or "alternative"

## ✅ Quick Reference

**To reproduce our 84.9% mAP results:**
1. Use `experiments/stitchers/pcb_half_stitcher.py`
2. Generate 300 augmented images
3. Combine with original dataset
4. Train for 50 epochs
5.  Fine-tune with focal loss

**NOT needed for reproduction:**
- Full stitching (pcb_stitcher_full_img.py)
- Other augmentation libraries beyond what's in requirements.txt
- Specialized hardware (though GPU recommended)

---

**Last Updated**: 2026
**Model Version**: 1.0.0
**Training Dataset**: Half-stitched augmentation + original images
