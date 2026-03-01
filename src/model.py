import torch
from transformers import DeformableDetrForObjectDetection


def build_model(model_name, num_classes, device):
    """Build and initialize DETR model
    
    Args:
        model_name: HuggingFace model name
        num_classes: Number of defect classes
        device: Device to load model on
        
    Returns:
        model: Initialized DETR model
    """
    model = DeformableDetrForObjectDetection.from_pretrained(
        model_name,
        num_labels=num_classes,
        ignore_mismatched_sizes=True
    )
    model.to(device)
    return model


def load_checkpoint(model, checkpoint_path, device='cpu'):
    """Load model from checkpoint
    
    Args:
        model: Model instance
        checkpoint_path: Path to checkpoint file
        device: Device to load on
        
    Returns:
        checkpoint: Loaded checkpoint dictionary
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return checkpoint


def save_checkpoint(model, epoch, val_loss, save_path):
    """Save model checkpoint
    
    Args:
        model: Model instance
        epoch: Current epoch number
        val_loss: Validation loss
        save_path: Path to save checkpoint
    """
    checkpoint = {
        "epoch": epoch,
        "val_loss": val_loss,
        "model": model.state_dict()
    }
    torch.save(checkpoint, save_path)
    return save_path
