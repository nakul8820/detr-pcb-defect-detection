import os
import random

import numpy as np
import torch
import albumentations as A
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    """Custom collate function for DataLoader"""
    pixel_values = torch.stack([item[0] for item in batch])
    pixel_mask = torch.stack([item[1] for item in batch])
    labels = [item[2] for item in batch]
    return {"pixel_values": pixel_values, "pixel_mask": pixel_mask, "labels": labels}


def get_transforms(image_size=800):
    """Get augmentation transforms for training
    
    Args:
        image_size: Target image size
        
    Returns:
        train_transform: Training augmentations
        val_transform: Validation augmentations
    """
    train_transform = A.Compose([
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(
            min_height=image_size,
            min_width=image_size,
            border_mode=0,
            value=(0, 0, 0)
        ),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.Blur(blur_limit=3, p=0.2),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))

    val_transform = A.Compose([
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(
            min_height=image_size,
            min_width=image_size,
            border_mode=0,
            value=(0, 0, 0)
        ),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))

    return train_transform, val_transform


def extract_loss_value(loss_dict, key, default=0.0):
    """Extract loss value from loss dictionary
    
    Args:
        loss_dict: Dictionary of losses
        key: Loss key to extract
        default: Default value if key not found
        
    Returns:
        loss_value: Extracted loss value
    """
    for k, v in loss_dict.items():
        if key in k:
            return v.item()
    return default


def visualize_predictions(image, boxes, labels, scores, class_names, colors, threshold=0.5, save_path=None):
    """Visualize model predictions on image
    
    Args:
        image: Input image (numpy array)
        boxes: Predicted bounding boxes
        labels: Predicted class labels
        scores: Prediction scores
        class_names: List of class names
        colors: List of colors for each class
        threshold: Confidence threshold
        save_path: Optional path to save visualization
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    ax.imshow(image)
    ax.axis("off")

    for box, lbl, score in zip(boxes, labels, scores):
        if score < threshold:
            continue
            
        x1, y1, x2, y2 = box.tolist()
        cls_idx = lbl.item()
        cls_name = class_names[cls_idx] if cls_idx < len(class_names) else f"cls_{cls_idx}"
        color = colors[cls_idx % len(colors)]

        ax.add_patch(patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2.5, edgecolor=color, facecolor="none"
        ))
        ax.text(
            x1, max(y1 - 5, 0),
            f"{cls_name} {score:.2f}",
            fontsize=9, color="white", fontweight="bold",
            bbox=dict(facecolor=color, edgecolor="none", pad=2, alpha=0.9)
        )

    ax.set_title(
        f"{len([s for s in scores if s >= threshold])} defect(s) detected | threshold={threshold}",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"📸 Saved → {save_path}")
    
    plt.show()


def plot_training_history(history, save_path=None):
    """Plot training and validation loss curves
    
    Args:
        history: Dictionary with 'train' and 'val' loss lists
        save_path: Optional path to save plot
    """
    plt.figure(figsize=(10, 6))
    plt.plot(history['train'], label='Training Loss', linewidth=2)
    plt.plot(history['val'], label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training History', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"📊 Saved → {save_path}")
    
    plt.show()


def print_system_info():
    """Print system and CUDA information"""
    print("System Information:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA: {torch.version.cuda if torch.cuda.is_available() else 'Not available'}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        memory_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        print(f"  Memory: {memory_gb} GB")
    else:
        print("  GPU: None")
    print()
