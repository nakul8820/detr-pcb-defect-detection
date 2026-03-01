# Quick Start Guide

This guide will help you get started with training and inference quickly.

## Setup (5 minutes)

1. **Clone and setup environment**
   ```bash
   git clone https://github.com/yourusername/detr-pcb-defect-detection.git
   cd detr-pcb-defect-detection
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Prepare dataset**
   - Download augmented PCB defect dataset from Kaggle:
   ```python
   import kagglehub
   path = kagglehub.dataset_download("nakul8820/pcb-dataset-with-augmentations")
   print(f"Dataset path: {path}")
   ```
   - Or download manually from https://www.kaggle.com/datasets/nakul8820/pcb-dataset-with-augmentations
   - Extract to `data/PCB_DATASET/`
   - Verify structure matches `data/README.md`

## Training

### Start Training (Basic)
```bash
python scripts/train.py
```

This will:
- Load dataset from `data/PCB_DATASET/`
- Train for 50 epochs
- Save checkpoints to `checkpoints/`
- Save best model as `checkpoints/best_model.pt`
- Generate training curve in `outputs/training_history.png`

### Training with Custom Settings
```bash
python scripts/train.py --epochs 100 --batch-size 8
```

### Resume Training
```bash
python scripts/train.py --resume checkpoints/epoch_050.pt
```

## Inference

### Single Image
```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --image path/to/test_image.jpg \
    --threshold 0.5
```

### Batch Processing
```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --image path/to/test_images/ \
    --threshold 0.5 \
    --save-dir outputs/predictions
```

## Expected Results

After training:
- **Training loss**: Should decrease to ~0.5-1.0
- **Validation loss**: Should stabilize around 0.5-1.0
- **Inference**: Model should detect defects with 70-90% accuracy

## Troubleshooting

### Out of Memory
- Reduce batch size: `--batch-size 2`
- Reduce image size in `configs/config.py`

### CUDA Not Available
- Model will run on CPU (slower)
- Consider using smaller batch size

### Dataset Not Found
- Check `data/PCB_DATASET/` exists
- Verify directory structure matches expected format

## Next Steps

- Adjust hyperparameters in `configs/config.py`
- Experiment with data augmentation in `src/utils.py`
- Try different confidence thresholds for inference
- Fine-tune on your custom dataset

## Getting Help

- Check [README.md](README.md) for detailed documentation
- Review [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines
- Open an issue on GitHub for bugs or questions
