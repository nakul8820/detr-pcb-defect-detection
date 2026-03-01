# PCB Image Stitchers

Data augmentation scripts for creating diverse training samples by combining PCB images.

## 📋 Overview

These scripts generate augmented PCB images by stitching together multiple PCB images while properly merging their annotations. This increases dataset diversity and improves model generalization.

## 🔄 Stitching Strategies

### 1. Half Stitcher ⭐ **RECOMMENDED**

**File**: `pcb_half_stitcher.py`

**Strategy**: Combines the left half of one PCB with the right half of another PCB.

**Benefits**:
- Creates novel PCB layouts not seen in original data
- Maximum defect position variability
- Forces model to generalize to different board configurations
- Prevents overfitting to specific PCB designs
- Better performance on small defects

**Visual Example**: See `../results/mixed_50_50.jpg`

**Usage**:
```bash
python pcb_half_stitcher.py \
    --input /path/to/PCB_DATASET \
    --output /path/to/PCB_AUGMENTED_HALF \
    --num-samples 500 \
    --seed 42
```

**Output**:
- Augmented images in `output/images/`
- Merged annotations in `output/Annotations/`
- Same directory structure as original dataset

### 2. Full Image Stitcher

**File**: `pcb_stitcher_full_img.py`

**Strategy**: Places two complete PCB images side-by-side horizontally.

**Benefits**:
- Doubles the number of defects per image
- Larger scene context
- Useful for multi-board detection scenarios
- Preserves complete PCB layouts

**Visual Example**: See `../results/mixed_full.jpg`

**Usage**:
```bash
python pcb_stitcher_full_img.py \
    --input /path/to/PCB_DATASET \
    --output /path/to/PCB_AUGMENTED_FULL \
    --num-samples 500 \
    --seed 42
```

## 📊 Performance Comparison

| Strategy | mAP@0.5 | Best For |
|----------|---------|----------|
| Half Stitching | 84.9% | Small defects, generalization |
| Full Stitching | 83.5% | Large scenes, multi-board |
| No Stitching | 81.9% | Baseline |

**Recommendation**: Use **half stitching** for best overall performance.

## 🎯 How It Works

### Half Stitcher Process:
1. Load two random PCB images with annotations
2. Split each image vertically at 50%
3. Combine left half of image A with right half of image B
4. Adjust all bounding box coordinates for new image dimensions
5. Filter out boxes that were cut by the split line
6. Merge valid annotations from both halves
7. Save stitched image and merged XML annotation

### Full Stitcher Process:
1. Load two random PCB images with annotations
2. Resize both to same height if needed
3. Concatenate images horizontally
4. Shift annotations from second image by first image's width
5. Merge all annotations
6. Save composite image and merged XML annotation

## 🔧 Configuration

### Command Line Arguments

```bash
--input PATH         # Input dataset directory
--output PATH        # Output directory for augmented data
--num-samples INT    # Number of augmented images to generate (default: 500)
--seed INT           # Random seed for reproducibility (default: 42)
```

### Directory Structure Requirements

**Input** (must follow this structure):
```
input/
├── images/
│   ├── class1/
│   │   ├── img1.jpg
│   │   └── img2.jpg
│   └── class2/
└── Annotations/
    ├── class1/
    │   ├── img1.xml
    │   └── img2.xml
    └── class2/
```

**Output** (automatically created):
```
output/
├── images/
│   └── augmented/
│       ├── stitched_001.jpg
│       └── stitched_002.jpg
└── Annotations/
    └── augmented/
        ├── stitched_001.xml
        └── stitched_002.xml
```

## 💡 Best Practices

### When to Use Half Stitching
✅ Training from scratch
✅ Small to medium defects
✅ Need maximum diversity
✅ Prevent overfitting

### When to Use Full Stitching
✅ Large defect types
✅ Multi-board scenarios
✅ Need more defects per image
✅ Computational efficiency (fewer, larger images)

### General Tips
1. Generate 500-1000 augmented images for best results
2. Combine with original dataset (don't replace it)
3. Use same train/val/test split after augmentation
4. Monitor per-class AP to ensure balanced improvement
5. Adjust `--num-samples` based on original dataset size

## 🚀 Integration with Training

### Step 1: Generate Augmented Data
```bash
python pcb_half_stitcher.py \
    --input data/PCB_DATASET \
    --output data/PCB_AUGMENTED \
    --num-samples 500
```

### Step 2: Combine with Original Data
```bash
# Copy augmented images to original dataset
cp -r data/PCB_AUGMENTED/images/* data/PCB_DATASET/images/
cp -r data/PCB_AUGMENTED/Annotations/* data/PCB_DATASET/Annotations/
```

### Step 3: Train on Augmented Dataset
```bash
python scripts/train.py --data-root data/PCB_DATASET
```

## 📝 Annotation Format

Both stitchers maintain Pascal VOC XML format:

```xml
<annotation>
    <filename>stitched_001.jpg</filename>
    <size>
        <width>1600</width>
        <height>800</height>
    </size>
    <object>
        <name>missing_hole</name>
        <bndbox>
            <xmin>150</xmin>
            <ymin>200</ymin>
            <xmax>180</xmax>
            <ymax>230</ymax>
        </bndbox>
    </object>
</annotation>
```

All coordinates are automatically adjusted during stitching.

## 🔍 Quality Checks

The scripts include automatic validation:
- ✅ Bounding boxes within image boundaries
- ✅ Valid box dimensions (width > 0, height > 0)
- ✅ Proper XML structure
- ✅ Coordinate consistency

Invalid boxes are automatically filtered out.

## 🐛 Troubleshooting

**Issue**: "No images found"
- Check input directory structure matches requirements
- Ensure images are in `.jpg` format
- Verify annotations exist for each image

**Issue**: "Annotations not merging correctly"
- Check XML files are valid Pascal VOC format
- Ensure bounding box coordinates are in correct format
- Verify class names match original dataset

**Issue**: "Output images look incorrect"
- Try different random seed
- Check input image quality
- Verify aspect ratios are reasonable

## 📚 Technical Details

### Dependencies
- OpenCV (cv2)
- NumPy
- XML ElementTree
- Python 3.8+

### Performance
- **Half Stitcher**: ~0.5-1 sec per image pair
- **Full Stitcher**: ~0.3-0.7 sec per image pair
- Memory efficient (processes one pair at a time)

### Limitations
- Only works with horizontal stitching
- Assumes similar PCB image sizes
- Requires valid XML annotations
- JPEG format only (easily extendable)

## 🤝 Contributing

Ideas for improvements:
- Vertical stitching support
- Custom split ratios (e.g., 30-70 instead of 50-50)
- Multi-image stitching (4-way grid)
- Automatic optimal split line detection
- Support for other image formats

See [CONTRIBUTING.md](../../CONTRIBUTING.md) for guidelines.
