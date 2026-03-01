import os
import sys
import argparse
from pathlib import Path

import cv2
import torch
from transformers import AutoImageProcessor

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config, DEFECT_CLASSES, COLORS
from src.model import build_model, load_checkpoint
from src.utils import visualize_predictions


@torch.no_grad()
def predict_image(model, processor, image_path, device, threshold=0.5):
    """Run inference on a single image
    
    Args:
        model: Trained DETR model
        processor: Image processor
        image_path: Path to input image
        device: Device to run inference on
        threshold: Confidence threshold
        
    Returns:
        image: Input image (numpy array)
        boxes: Predicted bounding boxes
        labels: Predicted class labels
        scores: Prediction scores
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    H, W = image.shape[:2]

    inputs = processor(images=image, return_tensors="pt")
    outputs = model(
        pixel_values=inputs["pixel_values"].to(device),
        pixel_mask=inputs["pixel_mask"].to(device),
    )

    results = processor.post_process_object_detection(
        outputs,
        threshold=threshold,
        target_sizes=torch.tensor([[H, W]], device=device)
    )[0]

    return (
        image,
        results["boxes"].cpu(),
        results["labels"].cpu(),
        results["scores"].cpu(),
    )


def run_inference(checkpoint_path, image_path, threshold=0.5, save_dir=None):
    """Run inference on image(s)
    
    Args:
        checkpoint_path: Path to model checkpoint
        image_path: Path to image or directory of images
        threshold: Confidence threshold
        save_dir: Directory to save results
    """
    config = Config()
    
    print("Loading model...")
    processor = AutoImageProcessor.from_pretrained(config.MODEL_NAME)
    model = build_model(config.MODEL_NAME, config.NUM_CLASSES, config.DEVICE)
    checkpoint = load_checkpoint(model, checkpoint_path, config.DEVICE)
    print(f"✅ Model loaded from epoch {checkpoint['epoch']}")

    image_path = Path(image_path)
    
    if image_path.is_file():
        image_files = [image_path]
    elif image_path.is_dir():
        image_files = list(image_path.glob("*.jpg")) + list(image_path.glob("*.png"))
    else:
        raise ValueError(f"Invalid path: {image_path}")

    print(f"\nProcessing {len(image_files)} image(s)...")
    
    for img_file in image_files:
        print(f"\n📸 {img_file.name}")
        
        image, boxes, labels, scores = predict_image(
            model, processor, str(img_file), config.DEVICE, threshold
        )
        
        print(f"Detected {len(boxes)} defect(s):")
        for box, label, score in zip(boxes, labels, scores):
            cls_name = DEFECT_CLASSES[label.item()]
            box_coords = [round(x, 1) for x in box.tolist()]
            print(f"  {cls_name:<20} score={score:.3f}  box={box_coords}")
        
        if save_dir:
            save_path = os.path.join(save_dir, f"result_{img_file.name}")
            visualize_predictions(
                image, boxes, labels, scores,
                DEFECT_CLASSES, COLORS, threshold, save_path
            )
        else:
            visualize_predictions(
                image, boxes, labels, scores,
                DEFECT_CLASSES, COLORS, threshold
            )

    print("\n✅ Inference completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference with trained DETR model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--image", type=str, required=True, help="Path to image or directory")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save results")
    
    args = parser.parse_args()
    
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    
    run_inference(args.checkpoint, args.image, args.threshold, args.save_dir)
