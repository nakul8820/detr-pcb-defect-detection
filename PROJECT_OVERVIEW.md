# DETR PCB Defect Detection - Project Overview

## 📁 Project Structure

```
detr-pcb-defect-detection/
│
├── 📄 README.md                    # Main documentation
├── 📄 QUICKSTART.md               # Quick start guide
├── 📄 CONTRIBUTING.md             # Contribution guidelines
├── 📄 LICENSE                     # MIT License
├── 📄 requirements.txt            # Python dependencies
├── 📄 setup.py                    # Package setup
├── 📄 .gitignore                  # Git ignore rules
│
├── 📂 configs/                    # Configuration files
│   ├── __init__.py
│   ├── config.py                  # Main configuration
│   └── paths_example.py           # Path configuration template
│
├── 📂 src/                        # Source code
│   ├── __init__.py
│   ├── dataset.py                 # Dataset loading & preprocessing
│   ├── model.py                   # Model architecture & utilities
│   └── utils.py                   # Helper functions & visualization
│
├── 📂 scripts/                    # Executable scripts
│   ├── train.py                   # Training script
│   ├── inference.py               # Inference script
│   └── 📂 advanced/               # Advanced training methods
│       └── focal_loss_training.py # Focal loss fine-tuning
│
├── 📂 experiments/                # Experiments and results
│   ├── EXPERIMENTS.md             # Detailed documentation
│   ├── README.md                  # Experiments overview
│   ├── 📂 results/                # Training curves & visualizations
│   │   ├── loss_curves.png
│   │   ├── vanilla_loss_curves.png
│   │   ├── DeTr_with_data_aug_.png
│   │   ├── after_focal_loss_fine_tuning.png
│   │   ├── mixed_full.jpg
│   │   └── mixed_50_50.jpg
│   └── 📂 stitchers/              # Data augmentation scripts
│       ├── README.md
│       ├── pcb_half_stitcher.py
│       └── pcb_stitcher_full_img.py
│
├── 📂 data/                       # Dataset directory
│   └── README.md                  # Dataset setup instructions
│
├── 📂 examples/                   # Usage examples
│   └── usage_example.md           # Code examples
│
├── 📂 checkpoints/                # Model checkpoints
│   └── .gitkeep
│
├── 📂 outputs/                    # Training outputs
│   └── .gitkeep
│
└── 📂 .github/                    # GitHub configuration
    └── workflows/
        └── python-app.yml         # CI/CD workflow
```

## 🎯 Key Features

### 1. **Modular Architecture**
- Separation of concerns (dataset, model, utils, training, inference)
- Easy to extend and modify
- Clean, professional code structure

### 2. **Configuration Management**
- Centralized configuration in `configs/config.py`
- Easy parameter tuning
- Support for different devices (CUDA, MPS, CPU)

### 3. **Dataset Handling**
- Custom PyTorch Dataset for PCB defects
- XML annotation parsing
- Automatic train/val/test splitting
- Comprehensive data augmentation

### 4. **Training Pipeline**
- Command-line interface with arguments
- Resume training from checkpoints
- Early stopping with patience
- Learning rate scheduling
- Gradient clipping
- Automatic best model saving

### 5. **Inference Tools**
- Single image or batch processing
- Configurable confidence threshold
- Visualization with color-coded bounding boxes
- Save predictions to disk

### 6. **Documentation**
- Comprehensive README
- Quick start guide
- Code examples
- Contributing guidelines
- Inline code documentation
- Detailed experiments documentation

### 7. **Advanced Training Techniques**
- Focal Loss fine-tuning for hard examples
- PCB image stitching for data augmentation
- Two stitching strategies (half and full)
- Performance benchmarks and comparisons
- Kaggle dataset with augmentations

## 🚀 Quick Commands

### Installation
```bash
pip install -r requirements.txt
```

### Training
```bash
# Basic training
python scripts/train.py

# Custom parameters
python scripts/train.py --epochs 100 --batch-size 8

# Resume training
python scripts/train.py --resume checkpoints/epoch_050.pt
```

### Inference
```bash
# Single image
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --image path/to/image.jpg

# Batch processing
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --image path/to/images/ \
    --save-dir outputs/predictions
```

### Data Augmentation
```bash
# Generate augmented dataset (recommended)
python experiments/stitchers/pcb_half_stitcher.py \
    --input data/PCB_DATASET \
    --output data/PCB_AUGMENTED \
    --num-samples 500
```

### Advanced Training
```bash
# Focal loss fine-tuning
python scripts/advanced/focal_loss_training.py \
    --checkpoint checkpoints/epoch_050.pt \
    --epochs 20
```

## 📊 Performance Metrics

### Training Results

| Method | mAP@0.5 | mAP@0.5:0.95 | Improvement |
|--------|---------|--------------|-------------|
| Vanilla DETR | 79.4% | 41.0% | Baseline |
| + Data Augmentation | 81.9% | 43.3% | +2.0% |
| + Focal Loss | Best | Best | Further gains |

### Per-Class Performance (with Data Augmentation)

| Defect Class | AP@0.5 | Improvement |
|--------------|--------|-------------|
| missing_hole | 97.0% | +2.9% |
| mouse_bite | 88.1% | +4.9% |
| open_circuit | 76.9% | +4.0% |
| short | 78.8% | +1.4% |
| spur | 84.2% | -1.0% |
| spurious_copper | 84.2% | +5.2% |

## 📊 Model Details

- **Architecture**: Deformable DETR (Detection Transformer)
- **Base Model**: SenseTime/deformable-detr
- **Input Size**: 800x800 (configurable)
- **Number of Classes**: 6 defect types
- **Training**: End-to-end with mixed learning rates

## 🎨 Defect Classes

1. **missing_hole** - Missing drill holes
2. **mouse_bite** - Mouse bite defects
3. **open_circuit** - Open circuit defects
4. **short** - Short circuit defects
5. **spur** - Spur defects
6. **spurious_copper** - Spurious copper defects

## 🔧 Configuration Options

Key parameters in `configs/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EPOCHS` | 50 | Number of training epochs |
| `BATCH_SIZE` | 4 | Batch size for training |
| `LR_BACKBONE` | 1e-5 | Learning rate for backbone |
| `LR_TRANSFORMER` | 1e-4 | Learning rate for transformer |
| `IMAGE_SIZE` | 800 | Input image size |
| `PATIENCE` | 10 | Early stopping patience |
| `GRAD_CLIP` | 0.1 | Gradient clipping threshold |

## 📈 Expected Performance

- **Training Time**: ~2-4 hours (50 epochs on GPU)
- **Inference Speed**: ~100-200ms per image (GPU)
- **Detection Accuracy**: 70-90% (depends on dataset quality)

## 🛠️ Customization

### Add New Defect Class
1. Update `DEFECT_CLASSES` in `configs/config.py`
2. Update `NUM_CLASSES` accordingly
3. Prepare dataset with new class annotations

### Modify Augmentation
Edit `get_transforms()` in `src/utils.py`:
```python
A.RandomRotate90(p=0.5),
A.ShiftScaleRotate(p=0.5),
```

### Change Model
Update `MODEL_NAME` in `configs/config.py`:
```python
MODEL_NAME = "facebook/detr-resnet-50"
```

## 📦 Dependencies

Core libraries:
- PyTorch 2.0+
- Transformers 4.30+
- Albumentations 1.3+
- OpenCV 4.8+
- scikit-learn 1.3+

## 💾 Datasets

### Original Dataset
- PCB defect images with Pascal VOC annotations
- 6 defect classes
- Multiple samples per class

### Augmented Dataset (Kaggle)
- Extended with PCB image stitching
- Half-stitching strategy for diversity
- Ready-to-use train/val/test splits
- Improved generalization performance

See [experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md) for dataset details.

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📝 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

## 🔗 Resources

- [Deformable DETR Paper](https://arxiv.org/abs/2010.04159)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [PyTorch Documentation](https://pytorch.org/docs/)

## 💡 Tips

1. **Start Small**: Begin with a small subset to verify everything works
2. **Monitor Training**: Check loss curves in `outputs/training_history.png`
3. **Adjust Threshold**: Tune confidence threshold based on precision/recall needs
4. **Use GPU**: Training on CPU is very slow (20-50x slower)
5. **Save Checkpoints**: Regular checkpoints prevent loss of progress

## 🆘 Support

For issues, questions, or suggestions:
- Open an issue on GitHub
- Check existing issues for solutions
- Review documentation thoroughly

---

**Status**: ✅ Ready for GitHub deployment
**Version**: 1.0.0
**Last Updated**: 2024
