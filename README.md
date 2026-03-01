# DETR PCB Defect Detection

A deep learning project for detecting defects in Printed Circuit Boards (PCBs) using Deformable DETR (DEtection TRansformer).

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/pytorch-2.0+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 📋 Overview

This project implements an object detection system for identifying various defects in PCB manufacturing using the Deformable DETR architecture. The model can detect 6 types of common PCB defects with high accuracy.

### Defect Classes

- `missing_hole` - Missing drill holes
- `mouse_bite` - Mouse bite defects
- `open_circuit` - Open circuit defects
- `short` - Short circuit defects
- `spur` - Spur defects
- `spurious_copper` - Spurious copper defects

## 🏗️ Project Structure

```
detr-pcb-defect-detection/
│
├── configs/
│   ├── __init__.py
│   └── config.py              # Configuration parameters
│
├── src/
│   ├── __init__.py
│   ├── dataset.py             # Dataset loading and preprocessing
│   ├── model.py               # Model architecture and utilities
│   └── utils.py               # Helper functions and visualization
│
├── scripts/
│   ├── train.py               # Training script
│   ├── inference.py           # Inference script
│   └── advanced/
│       └── focal_loss_training.py  # Focal loss fine-tuning
│
├── app/                       # FastAPI web application
│   ├── main.py                # FastAPI app
│   ├── templates/             # HTML templates
│   └── README.md              # App documentation
│
├── experiments/               # Experiments and results
│   ├── EXPERIMENTS.md        # Detailed experiment documentation
│   ├── README.md             # Experiments overview
│   ├── results/              # Training curves and visualizations
│   └── stitchers/            # Data augmentation scripts
│
├── data/                      # Dataset directory (not included)
├── checkpoints/               # Model checkpoints
├── outputs/                   # Training outputs and predictions
│
├── requirements.txt           # Python dependencies
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- 8GB+ GPU memory for training

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/detr-pcb-defect-detection.git
cd detr-pcb-defect-detection
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Dataset Setup

**Option 1: Download Augmented Dataset from Kaggle** (Recommended) ⭐

The augmented dataset with half-stitching is available on Kaggle:

```python
import kagglehub

# Download augmented dataset (includes original + half-stitched images)
path = kagglehub.dataset_download("nakul8820/pcb-dataset-with-augmentations")
print("Dataset path:", path)
```

**Dataset Features**:
- ✅ Original PCB images (693 samples)
- ✅ Half-stitched augmented images (500+ samples)
- ✅ Ready-to-use annotations in Pascal VOC XML format
- ✅ Pre-organized directory structure
- ✅ Augmentation scripts included in `mixed_sample/` directory

**Option 2: Download Original Dataset**

If you want to generate augmentations yourself:

```python
import kagglehub

# Download original dataset
path = kagglehub.dataset_download("akhatova/pcb-defects")
print("Dataset path:", path)

# Then generate augmentations using our stitcher
python experiments/stitchers/pcb_half_stitcher.py \
    --input <dataset_path>/PCB_DATASET \
    --output data/PCB_AUGMENTED \
    --num-samples 500
```

**Option 3: Manual Download**

1. Visit [Kaggle Dataset - PCB with Augmentations](https://www.kaggle.com/datasets/nakul8820/pcb-dataset-with-augmentations)
2. Download and extract to `data/PCB_DATASET/`
3. Verify structure:

```bash
data/PCB_DATASET/
├── images/
│   ├── missing_hole/
│   ├── mouse_bite/
│   ├── open_circuit/
│   ├── short/
│   ├── spur/
│   ├── spurious_copper/
│   └── mixed/           # Half-stitched images
│   └── mixed1/          # Full-stitched images
└── Annotations/
    ├── missing_hole/
    ├── mouse_bite/
    ├── open_circuit/
    ├── short/
    ├── spur/
    ├── spurious_copper/
    ├── mixed/           # Half-stitched images
    └── mixed1/          # Full-stitched images      
        
```

**Note**: The augmented dataset uses half-stitching augmentation, which was proven to improve mAP by +3.0% in our experiments.
**Augmented Dataset**: The recommended augmented dataset is now available on Kaggle at [nakul8820/pcb-dataset-with-augmentations](https://www.kaggle.com/datasets/nakul8820/pcb-dataset-with-augmentations). It includes original PCB images plus 500+ half-stitched augmented samples, providing improved training performance (+3.0% mAP). See [experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md) for details on the augmentation strategy.

## 🎓 Training

### Basic Training

```bash
python scripts/train.py
```

### Training with Custom Parameters

```bash
python scripts/train.py \
    --data-root /path/to/dataset \
    --epochs 100 \
    --batch-size 8
```

### Resume Training from Checkpoint

```bash
python scripts/train.py --resume checkpoints/epoch_050.pt
```

### Training Configuration

Key parameters can be modified in `configs/config.py`:

- `EPOCHS`: Number of training epochs (default: 50)
- `BATCH_SIZE`: Batch size (default: 4)
- `LR_BACKBONE`: Learning rate for backbone (default: 1e-5)
- `LR_TRANSFORMER`: Learning rate for transformer (default: 1e-4)
- `IMAGE_SIZE`: Input image size (default: 800)
- `PATIENCE`: Early stopping patience (default: 10)

## 🔍 Inference

### Single Image Inference

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --image path/to/image.jpg \
    --threshold 0.5
```

### Batch Inference on Directory

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --image path/to/images/ \
    --threshold 0.5 \
    --save-dir outputs/predictions
```

### Parameters

- `--checkpoint`: Path to trained model checkpoint
- `--image`: Path to image file or directory
- `--threshold`: Confidence threshold for predictions (default: 0.5)
- `--save-dir`: Directory to save prediction visualizations

## 🌐 Web Application

A production-ready FastAPI web application is included for easy deployment and demonstration.

### Quick Start

```bash
# Run the web application
python app/main.py
```

Then open http://localhost:8000 in your browser.

### Features

- 🔐 User authentication system
- 📸 Drag-and-drop image upload
- 🔬 Real-time defect detection
- 📊 Side-by-side original/annotated comparison
- 📱 Modern, responsive UI
- 📝 Auto-generated API documentation

### Test Credentials

- Username: `student` | Password: `pcb123`
- Username: `admin` | Password: `admin123`
- Username: `inspector` | Password: `inspect123`

### API Endpoints

- **GET** `/` - Home page
- **GET** `/docs` - Interactive API documentation
- **POST** `/login` - User authentication
- **POST** `/predict` - Defect detection (requires login)
- **POST** `/logout` - Logout

See [app/README.md](app/README.md) for detailed documentation, deployment guide, and API usage examples.

## 🔬 Advanced Training Strategies

This project includes advanced training techniques for improved performance:

### Data Augmentation with PCB Stitching
Generate augmented training data by combining PCB images:

```bash
# Half-stitching (recommended for best results)
python experiments/stitchers/pcb_half_stitcher.py \
    --input data/PCB_DATASET \
    --output data/PCB_AUGMENTED_HALF \
    --num-samples 500

# Full stitching (for larger scenes)
python experiments/stitchers/pcb_stitcher_full_img.py \
    --input data/PCB_DATASET \
    --output data/PCB_AUGMENTED_FULL \
    --num-samples 500
```

### Focal Loss Fine-tuning
Improve performance on hard examples and rare classes:

```bash
# After base training, fine-tune with focal loss
python scripts/advanced/focal_loss_training.py \
    --checkpoint checkpoints/epoch_050.pt \
    --epochs 20
```

**Results**: Data augmentation improves mAP by +3%, focal loss adds further refinement.

See [experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md) for detailed analysis and results.

## 📊 Model Architecture

This project uses **Deformable DETR** (DEtection TRansformer), which offers:

- Efficient attention mechanisms for object detection
- Multi-scale deformable attention modules
- End-to-end trainable architecture
- No need for hand-crafted anchor boxes or NMS

**Base Model**: `SenseTime/deformable-detr` (from HuggingFace Transformers)

## 🎯 Features

- **Data Augmentation**: Comprehensive augmentation pipeline using Albumentations
  - Horizontal flipping
  - Brightness/contrast adjustment
  - Gaussian blur
  - Gaussian noise

- **Training Features**:
  - Mixed learning rates for backbone and transformer
  - Cosine annealing learning rate schedule
  - Gradient clipping
  - Early stopping with patience
  - Checkpoint saving (best + periodic)

- **Visualization**:
  - Training loss curves
  - Prediction visualizations with bounding boxes
  - Class-specific color coding

## 📈 Results

The model achieves high accuracy in detecting PCB defects across all six classes.

### Performance Metrics

| Method | mAP@0.5 | mAP@0.5:0.95 | Epochs |
|--------|---------|--------------|--------|
| Vanilla DETR | 79.4% | 41.0% | 50 |
| + Data Augmentation | 81.9% | 43.3% | 50 |
| + Focal Loss Fine-tuning |84.9 %| Best 44.9%| 70 |

### Per-Class Performance (with Data Augmentation)

| Defect Class | AP@0.5 |
|--------------|--------|
| missing_hole | 97.0% |
| mouse_bite | 88.1% |
| open_circuit | 76.9% |
| short | 78.8% |
| spur | 84.2% |
| spurious_copper | 84.2% |

Training typically converges within 30-50 epochs with early stopping. See [experiments/](experiments/) for detailed results and advanced training strategies.

## 🛠️ Key Components

### Dataset (`src/dataset.py`)
- Custom PyTorch Dataset for PCB defect detection
- XML annotation parsing
- Train/validation/test splitting
- Class distribution statistics

### Model (`src/model.py`)
- Model building and initialization
- Checkpoint loading and saving
- Transfer learning from pretrained DETR

### Utils (`src/utils.py`)
- Data augmentation transforms
- Custom collate function for DataLoader
- Visualization utilities
- Training history plotting
- System information display

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Deformable DETR paper: [Deformable DETR: Deformable Transformers for End-to-End Object Detection](https://arxiv.org/abs/2010.04159)
- HuggingFace Transformers library
- PCB defect dataset contributors

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

## 🔗 Useful Links

- [Deformable DETR Paper](https://arxiv.org/abs/2010.04159)
- [HuggingFace Model Card](https://huggingface.co/SenseTime/deformable-detr)
- [Transformers Documentation](https://huggingface.co/docs/transformers)

---

**Note**: This project is for educational and research purposes. Make sure to comply with the dataset license terms when using this code.
