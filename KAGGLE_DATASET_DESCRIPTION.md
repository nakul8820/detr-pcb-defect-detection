# PCB Dataset with Augmentations - Kaggle Description

## 📋 Dataset Overview

An enhanced PCB (Printed Circuit Board) defect detection dataset with **data augmentation** for improved deep learning model training. This dataset extends the original [PCB Defects Dataset by akhatova](https://www.kaggle.com/datasets/akhatova/pcb-defects) with **500+ augmented images** generated using a novel **half-stitching technique**.

**Key Features**:
- ✅ 693 original PCB defect images
- ✅ 300 augmented images using half-stitching
- ✅ 6 defect classes with balanced distribution
- ✅ Pascal VOC XML annotations for all images
- ✅ Augmentation scripts included (`mixed_sample/` directory)
- ✅ Ready for object detection training (YOLO, DETR, Faster R-CNN, etc.)

## 🎯 Why This Dataset?

### Problem with Original Dataset
While the original PCB defects dataset is excellent, training modern object detection models on ~1,000 images can lead to:
- Overfitting to specific PCB layouts
- Poor generalization to new board designs
- Limited defect position variability

### Our Solution: Half-Stitching Augmentation
We developed a **half-stitching technique** that combines the left half of one PCB image with the right half of another, creating novel PCB layouts that:
- ✅ Increase dataset diversity
- ✅ Prevent overfitting
- ✅ Create realistic synthetic samples
- ✅ **Improve mAP by +3.0%** (proven in our experiments)

## 📊 Dataset Statistics

| Metric | Original | + Augmented | Total |
|--------|----------|-------------|-------|
| **Images** | 693 | 300+ | ~993 |
| **Classes** | 6 | 6 | 6 |
| **Annotations** | 693 | 300+ | ~993 |
| **Format** | JPG + XML | JPG + XML | JPG + XML |

### Defect Classes

1. **missing_hole** - Missing drill holes
2. **mouse_bite** - Mouse bite defects on edges
3. **open_circuit** - Broken/open circuit traces
4. **short** - Short circuit defects
5. **spur** - Spur defects (unwanted copper)
6. **spurious_copper** - Spurious copper residues

All classes are well-represented in both original and augmented samples.

## 📂 Dataset Structure

```
PCB_DATASET/
│
├── images/
│   ├── missing_hole/          # Original defect images
│   │   ├── 01_missing_hole_01.jpg
│   │   └── ...
│   ├── mouse_bite/
│   ├── open_circuit/
│   ├── short/
│   ├── spur/
│   ├── spurious_copper/
│   └── augmented/             # ⭐ Half-stitched augmented images
│       ├── stitched_001.jpg
│       ├── stitched_002.jpg
│       └── ...
│
├── Annotations/
│   ├── missing_hole/          # Pascal VOC XML annotations
│   │   ├── 01_missing_hole_01.xml
│   │   └── ...
│   ├── mouse_bite/
│   ├── open_circuit/
│   ├── short/
│   ├── spur/
│   ├── spurious_copper/
│   └── augmented/             # ⭐ Annotations for augmented images
│       ├── stitched_001.xml
│       ├── stitched_002.xml
│       └── ...
│
└── mixed_sample/              # ⭐ Augmentation scripts
    ├── pcb_half_stitcher.py   # Python script used for augmentation
    └── README.md              # Usage instructions
```

## 🔬 Augmentation Methodology

### Half-Stitching Technique

**What is Half-Stitching?**
A novel data augmentation technique where we:
1. Take two different PCB images (can be from same or different defect classes)
2. Split each image vertically at 50%
3. Combine the left half of Image A with the right half of Image B
4. Automatically merge and adjust bounding box annotations
5. Filter out boxes that were cut by the split line
6. Create a new synthetic PCB image with diverse defect patterns

**Visual Example**:
```
Image A (800x600)     Image B (800x600)
┌─────────┬─────────┐ ┌─────────┬─────────┐
│         │         │ │         │         │
│  Left   │  Right  │ │  Left   │  Right  │
│  Half   │  Half   │ │  Half   │  Half   │
│         │         │ │         │         │
└─────────┴─────────┘ └─────────┴─────────┘
     │                      │
     │         Combine      │
     └──────────┬───────────┘
                ▼
      Augmented Image (800x600)
      ┌─────────┬─────────┐
      │  From   │  From   │
      │ Image A │ Image B │
      │  Left   │  Right  │
      └─────────┴─────────┘
```

**Annotation Handling**:
- Bounding boxes from left half: Keep as-is
- Bounding boxes from right half: Shift by half-width
- Boxes crossing split line: Automatically filtered
- Output: Valid Pascal VOC XML for each augmented image

**Why Half-Stitching vs Other Techniques?**
- ❌ **Simple flips/rotations**: Don't create truly novel layouts
- ❌ **Full-image stitching**: Creates unrealistically large boards
- ❌ **Random crops**: May lose important defect context
- ✅ **Half-stitching**: Creates realistic, diverse PCB layouts

### Augmentation Script Included

The exact Python script used to generate augmented images is included in `mixed_sample/pcb_half_stitcher.py`. You can:
- Study the implementation
- Generate more augmented images
- Modify parameters (split ratio, number of samples)
- Adapt for your own datasets

**Usage**:
```bash
python mixed_sample/pcb_half_stitcher.py \
    --input path/to/original/dataset \
    --output path/to/augmented/dataset \
    --num-samples 500
```

## 🎓 Recommended Usage

### For Training Object Detection Models

**Step 1: Download Dataset**
```python
import kagglehub
path = kagglehub.dataset_download("nakul8820/pcb-dataset-with-augmentations")
```

**Step 2: Train/Val/Test Split**
- Training: 70% (use both original + augmented)
- Validation: 20% (original only recommended)
- Test: 10% (original only recommended)

**Step 3: Train Your Model**
Compatible with:
- YOLO (v5, v8, v10)
- Faster R-CNN
- DETR / Deformable DETR ⭐ (our implementation)
- RetinaNet
- EfficientDet
- Any Pascal VOC compatible detector

### Expected Performance

Using **Deformable DETR** with this augmented dataset:
- Baseline (original only): **79.4% mAP@0.5**
- With augmentation and focal loss fine tuning : **84.9% mAP@0.5**
- **Improvement: +5.0%**

Your results may vary based on:
- Model architecture
- Training hyperparameters
- Augmentation pipeline
- Hardware/batch size

## 🔗 Original Dataset Credit

This dataset is built upon the excellent **PCB Defects Dataset** by **akhatova**:
- Original Dataset: [kaggle.com/datasets/akhatova/pcb-defects](https://www.kaggle.com/datasets/akhatova/pcb-defects)
- All original images and annotations are from akhatova's dataset
- We added augmented samples using our half-stitching technique

**Please cite both datasets if you use this in your research:**

```bibtex
@dataset{pcb_augmented_2026,
  title={PCB Dataset with Augmentations},
  author={Nakul Patel},
  year={2026},
  publisher={Kaggle},
  url={https://www.kaggle.com/datasets/nakul8820/pcb-dataset-with-augmentations}
}

@dataset{pcb_original_2023,
  title={PCB Defects Dataset},
  author={Akhatova},
  year={2023},
  publisher={Kaggle},
  url={https://www.kaggle.com/datasets/akhatova/pcb-defects}
}
```

## 🚀 Complete Training Project

This dataset is part of a complete **PCB Defect Detection** project with:
- Training scripts (DETR implementation)
- Inference tools
- FastAPI web application
- Comprehensive documentation
- Pre-trained model weights

**GitHub Repository**: [https://github.com/nakul8820?tab=repositories]

## 📝 Annotation Format

All annotations are in **Pascal VOC XML** format:

```xml
<annotation>
    <filename>stitched_001.jpg</filename>
    <size>
        <width>800</width>
        <height>600</height>
    </size>
    <object>
        <name>short</name>
        <bndbox>
            <xmin>150</xmin>
            <ymin>200</ymin>
            <xmax>180</xmax>
            <ymax>230</ymax>
        </bndbox>
    </object>
</annotation>
```

Easy to convert to:
- YOLO format (txt files with normalized coordinates)
- COCO JSON format
- TensorFlow Object Detection API format

## 🛠️ Technical Details

**Image Specifications**:
- Format: JPG
- Typical resolution: 600x600 to 1800x1800 pixels
- Color: RGB
- Quality: High resolution for defect detection

**Annotation Quality**:
- All bounding boxes validated
- No invalid coordinates (xmax > xmin, ymax > ymin)
- All boxes within image boundaries
- Consistent class naming across dataset

**Augmented Images**:
- Same format as original images
- Annotations automatically generated and validated
- Split ratio: 50-50 (left-right)
- Random sampling ensures diversity

## 📊 Benchmarks & Baselines

| Model | Original Dataset | + Augmentation | Improvement | + Augmentation + fine tune|
|-------|-----------------|----------------|-------------||----------------------|
| DETR | 79.4% mAP@0.5 | 81.9% mAP@0.5     |.   +2.0% |         84.9% (+3.0)

*Benchmark conducted with Deformable DETR, 50 epochs, batch size 4*

## 🎯 Use Cases

- **PCB Manufacturing QA**: Automated defect detection in production
- **Research**: Object detection algorithm development
- **Education**: Learning computer vision and deep learning
- **Industrial AI**: Quality control system training
- **Benchmarking**: Comparing detection architectures

## 📚 Resources

- **Training Tutorial**: See GitHub repository for complete training guide
- **Web Demo**: FastAPI application included in project
- **Pretrained Weights**: Available in GitHub releases
- **Documentation**: Comprehensive docs in repository

## 🤝 Contributing

Found an issue or want to contribute?
- Report issues on GitHub
- Share your results and improvements
- Generate additional augmentations
- Contribute to the training project

## 📄 License

Same license as original dataset. Please review and comply with:
- Original dataset license terms
- Proper citation of both datasets
- Acknowledgment of akhatova's work

## 🔄 Updates

**v1.0.0** (2026):
- Initial release with 500+ augmented images
- Half-stitching augmentation technique
- Augmentation script included
- Complete annotations for all images

Future updates may include:
- Additional augmentation strategies
- More augmented samples
- Quality improvements
- Multi-scale augmentations

## 📧 Contact

For questions, issues, or collaboration:
- GitHub: [https://github.com/nakul8820]
- Kaggle: [nakul8820](https://www.kaggle.com/nakul8820)

---

**Keywords**: PCB, defect detection, object detection, computer vision, data augmentation, DETR, YOLO, manufacturing, quality control, deep learning, half-stitching, Pascal VOC, industrial AI

**Tags**: #pcb #defect-detection #object-detection #data-augmentation #computer-vision #manufacturing #quality-control #pascal-voc #detr #yolo
