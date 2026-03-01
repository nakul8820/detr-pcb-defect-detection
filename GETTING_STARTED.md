# Complete Getting Started Guide

A comprehensive guide to get you from zero to a trained PCB defect detection model.

## 📋 Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Dataset Setup](#dataset-setup)
4. [Training Your First Model](#training-your-first-model)
5. [Running Inference](#running-inference)
6. [Advanced Training](#advanced-training)
7. [Troubleshooting](#troubleshooting)
8. [Next Steps](#next-steps)

## Prerequisites

### System Requirements

**Minimum**:
- Python 3.8+
- 8GB RAM
- 10GB disk space
- CPU (training will be slow)

**Recommended**:
- Python 3.9 or 3.10
- 16GB+ RAM
- NVIDIA GPU with 8GB+ VRAM
- 50GB disk space (for dataset and checkpoints)
- CUDA 11.8 or higher


### Knowledge Requirements

- Basic Python programming
- Familiarity with command line
- Understanding of machine learning concepts (helpful but not required)
- Basic knowledge of object detection (helpful but not required)

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/nakul8820/detr-pcb-defect-detection.git
cd detr-pcb-defect-detection
```

### Step 2: Create Virtual Environment

**On Linux/Mac**:
```bash
python -m venv venv
source venv/bin/activate
```

**On Windows**:
```bash
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**If you encounter issues**, try installing PyTorch separately first:

```bash
# For CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# For CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Then install other dependencies
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

Expected output:
```
PyTorch: 2.x.x
CUDA available: True  # or False if using CPU
```

## Dataset Setup

### Option 1: Download Original Dataset

1. Download the PCB defect dataset (link to be added)
2. Extract to `data/PCB_DATASET/`
3. Verify structure:

```bash
ls data/PCB_DATASET/
# Should show: images/ Annotations/
```

### Option 2: Use Kaggle Dataset (Recommended)

The augmented dataset is available on Kaggle with improved diversity:

```bash
# Install Kaggle CLI
pip install kaggle

# Configure Kaggle API (place kaggle.json in ~/.kaggle/)
# Download dataset
kaggle datasets download -d YOUR_DATASET_NAME -p data/

# Extract
unzip data/YOUR_DATASET_NAME.zip -d data/PCB_DATASET/
```

### Verify Dataset Structure

```bash
python -c "
import os
base = 'data/PCB_DATASET'
images = len([f for f in os.listdir(f'{base}/images') if f.endswith('.jpg')])
annots = len([f for f in os.listdir(f'{base}/Annotations') if f.endswith('.xml')])
print(f'Images: {images}, Annotations: {annots}')
"
```

## Training Your First Model

### Quick Start (Basic Training)

Train with default settings (recommended for first run):

```bash
python scripts/train.py
```

This will:
- Load the dataset from `data/PCB_DATASET/`
- Train for 50 epochs
- Save checkpoints to `checkpoints/`
- Generate training curve in `outputs/`

**Expected time**: 2-4 hours on GPU, 20-40 hours on CPU

### Monitor Training

Watch the output for:
```
Epoch 001/050 | Train 2.4567 | Val 2.3456 | LR 1.00e-04 | 120.5s
  ✅ New best val loss 2.3456 → checkpoints/best_model.pt
```

Key indicators:
- **Decreasing loss**: Good! Model is learning
- **Val loss < Train loss + 0.2**: Good! Not overfitting
- **Best model saved**: Checkpoint saved for inference

### Training with Custom Parameters

```bash
python scripts/train.py \
    --data-root data/PCB_DATASET \
    --epochs 100 \
    --batch-size 8
```

**Adjust batch size** based on GPU memory:
- 4GB VRAM: `--batch-size 2`
- 8GB VRAM: `--batch-size 4`
- 12GB VRAM: `--batch-size 6`
- 16GB+ VRAM: `--batch-size 8`

## Running Inference

### Single Image Inference

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --image path/to/test_image.jpg \
    --threshold 0.5
```

Output:
```
Loading model...
✅ Model loaded from epoch 45

📸 test_image.jpg
Detected 3 defect(s):
  short               score=0.876  box=[150.2, 200.5, 180.3, 230.8]
  mouse_bite          score=0.654  box=[350.1, 120.3, 380.5, 145.2]
  missing_hole        score=0.892  box=[500.0, 400.2, 520.5, 420.8]
```

### Batch Inference

Process multiple images:

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --image path/to/test_images/ \
    --threshold 0.5 \
    --save-dir outputs/predictions
```

Results saved to `outputs/predictions/` with visualizations.

### Adjusting Confidence Threshold

- **Higher threshold (0.7-0.9)**: Fewer false positives, might miss some defects
- **Lower threshold (0.3-0.5)**: Catch more defects, more false positives
- **Default (0.5)**: Good balance

Try different thresholds to match your needs:
```bash
# Conservative (high precision)
python scripts/inference.py ... --threshold 0.7

# Aggressive (high recall)
python scripts/inference.py ... --threshold 0.3
```

## Advanced Training

### Step 1: Generate Augmented Data

For best results, use data augmentation:

```bash
python experiments/stitchers/pcb_half_stitcher.py \
    --input data/PCB_DATASET \
    --output data/PCB_AUGMENTED \
    --num-samples 500
```

This creates 500 new augmented images using half-stitching.

### Step 2: Train with Augmented Data

```bash
python scripts/train.py \
    --data-root data/PCB_AUGMENTED \
    --epochs 50
```

**Expected improvement**: +3% mAP@0.5 compared to baseline

### Step 3: Fine-tune with Focal Loss (Optional)

For further improvements, especially on rare classes:

```bash
python scripts/advanced/focal_loss_training.py \
    --checkpoint checkpoints/epoch_050.pt \
    --epochs 20
```

**Expected improvement**: +1-2% on rare defect classes

### Complete Advanced Pipeline

```bash
# 1. Generate augmented data
python experiments/stitchers/pcb_half_stitcher.py \
    --input data/PCB_DATASET \
    --output data/PCB_AUGMENTED \
    --num-samples 500

# 2. Base training
python scripts/train.py \
    --data-root data/PCB_AUGMENTED \
    --epochs 50 \
    --batch-size 4

# 3. Focal loss fine-tuning
python scripts/advanced/focal_loss_training.py \
    --checkpoint checkpoints/epoch_050.pt \
    --epochs 20

# 4. Evaluate best model
python scripts/inference.py \
    --checkpoint checkpoints/focal_best.pt \
    --image data/test_images/ \
    --save-dir outputs/final_predictions
```

## Troubleshooting

### Out of Memory Error

**Symptom**:
```
RuntimeError: CUDA out of memory
```

**Solution**:
```bash
# Reduce batch size
python scripts/train.py --batch-size 2

# Or reduce image size in configs/config.py
IMAGE_SIZE = 640  # instead of 800
```

### CUDA Not Available

**Symptom**:
```
CUDA available: False
```

**Solution**:
1. Check CUDA installation: `nvidia-smi`
2. Reinstall PyTorch with correct CUDA version
3. If no GPU, training will use CPU (much slower)

### Dataset Not Found

**Symptom**:
```
RuntimeError: No samples found in data/PCB_DATASET
```

**Solution**:
1. Verify dataset path: `ls data/PCB_DATASET/`
2. Check directory structure matches expected format
3. Ensure images are `.jpg` and annotations are `.xml`

### Low Performance

**Symptom**:
- mAP < 70% after 50 epochs
- Val loss not decreasing

**Solutions**:
1. Check dataset quality and annotations
2. Use data augmentation
3. Train for more epochs
4. Verify learning rate is appropriate
5. Check for class imbalance issues

### Training Too Slow

**Symptom**:
- Each epoch takes >30 minutes on GPU
- Training estimated to take days

**Solutions**:
1. Reduce image size: `IMAGE_SIZE = 640`
2. Reduce batch size if currently large
3. Check GPU utilization: `nvidia-smi`
4. Ensure CUDA is being used: Check model device

## Next Steps

### After First Successful Training

1. **Evaluate Results**
   - Check training curves in `outputs/`
   - Run inference on test images
   - Analyze per-class performance

2. **Experiment with Augmentation**
   - Try half-stitching strategy
   - Generate 500-1000 augmented samples
   - Retrain and compare results

3. **Fine-tune Hyperparameters**
   - Adjust learning rates
   - Try different batch sizes
   - Experiment with augmentation probabilities

4. **Optimize for Production**
   - Tune confidence threshold
   - Measure inference speed
   - Consider model quantization

### Learning Resources

- **Documentation**:
  - [EXPERIMENTS.md](experiments/EXPERIMENTS.md) - Detailed training strategies
  - [TRAINING_PIPELINE.md](experiments/TRAINING_PIPELINE.md) - Visual guide
  - [README.md](README.md) - Full project documentation

- **Examples**:
  - `examples/usage_example.md` - Code examples
  - `experiments/results/` - Training curves and visualizations

- **Community**:
  - Open issues for questions
  - Check existing issues for solutions
  - Contribute improvements

### Deployment

Once you have a trained model:

1. **Export for Production**
   ```bash
   # Model is already saved as .pt checkpoint
   # Can be loaded directly for inference
   ```

2. **Create Inference Service**
   - Wrap inference script in REST API (Flask/FastAPI)
   - Add request validation
   - Implement batch processing
   - Add monitoring and logging

3. **Optimize Performance**
   - Use TorchScript for faster inference
   - Consider ONNX export for deployment
   - Implement caching for repeated requests

## Summary Checklist

- [ ] Python 3.8+ installed
- [ ] Virtual environment created and activated
- [ ] Dependencies installed successfully
- [ ] CUDA available (if using GPU)
- [ ] Dataset downloaded and verified
- [ ] First training completed successfully
- [ ] Inference working on test images
- [ ] Training curves look reasonable
- [ ] Ready to experiment with advanced features

## Getting Help

If you're stuck:

1. **Check documentation** - Most questions are answered in docs
2. **Search issues** - Someone may have had the same problem
3. **Open an issue** - Provide detailed error messages and steps to reproduce
4. **Ask the community** - Discussions tab for general questions

## Success Metrics

You'll know you're on the right track when:

✅ Training loss decreases smoothly
✅ Validation loss follows training loss closely
✅ Best model achieves 80%+ mAP@0.5
✅ Inference visualizations show correct detections
✅ Per-class AP is balanced across defect types

Happy training! 🚀
