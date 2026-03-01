# Example Usage Notebook
# This demonstrates basic usage patterns

## Setup
```python
import sys
sys.path.append('..')

from configs.config import Config, DEFECT_CLASSES, COLORS
from src.dataset import PCBDetectionDataset
from src.model import build_model, load_checkpoint
from src.utils import set_seed, get_transforms, visualize_predictions
```

## Load Configuration
```python
config = Config()
print(f"Device: {config.DEVICE}")
print(f"Number of classes: {config.NUM_CLASSES}")
print(f"Defect classes: {DEFECT_CLASSES}")
```

## Load Dataset
```python
from transformers import AutoImageProcessor

processor = AutoImageProcessor.from_pretrained(config.MODEL_NAME)
train_transform, val_transform = get_transforms(config.IMAGE_SIZE)

dataset = PCBDetectionDataset(
    root_dir=config.ROOT,
    processor=processor,
    transform=train_transform
)

print(f"Total samples: {len(dataset)}")
```

## Visualize Sample
```python
import matplotlib.pyplot as plt

# Get a sample
pixel_values, pixel_mask, labels = dataset[0]

print(f"Pixel values shape: {pixel_values.shape}")
print(f"Number of annotations: {len(labels['boxes'])}")
```

## Load Trained Model
```python
model = build_model(config.MODEL_NAME, config.NUM_CLASSES, config.DEVICE)
checkpoint = load_checkpoint(model, "checkpoints/best_model.pt", config.DEVICE)
print(f"Loaded model from epoch {checkpoint['epoch']}")
```

## Run Inference
```python
import torch
import cv2

@torch.no_grad()
def predict(image_path, threshold=0.5):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    H, W = image.shape[:2]
    
    inputs = processor(images=image, return_tensors="pt")
    outputs = model(
        pixel_values=inputs["pixel_values"].to(config.DEVICE),
        pixel_mask=inputs["pixel_mask"].to(config.DEVICE),
    )
    
    results = processor.post_process_object_detection(
        outputs,
        threshold=threshold,
        target_sizes=torch.tensor([[H, W]], device=config.DEVICE)
    )[0]
    
    return image, results["boxes"].cpu(), results["labels"].cpu(), results["scores"].cpu()

# Run on test image
image, boxes, labels, scores = predict("path/to/test/image.jpg")
visualize_predictions(image, boxes, labels, scores, DEFECT_CLASSES, COLORS)
```

## Training Loop Example
```python
from torch.utils.data import DataLoader
from src.utils import collate_fn

# Create dataloaders
train_loader = DataLoader(
    dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

# Training iteration
model.train()
for batch in train_loader:
    pixel_values = batch["pixel_values"].to(config.DEVICE)
    pixel_mask = batch["pixel_mask"].to(config.DEVICE)
    labels = [{k: v.to(config.DEVICE) for k, v in t.items()} for t in batch["labels"]]
    
    outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)
    loss = outputs.loss
    
    # Backward pass
    # optimizer.zero_grad()
    # loss.backward()
    # optimizer.step()
    
    print(f"Loss: {loss.item():.4f}")
    break  # Just one iteration for demo
```
