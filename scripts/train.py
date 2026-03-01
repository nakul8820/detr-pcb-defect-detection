import os
import sys
import time
import argparse

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import AutoImageProcessor

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from src.dataset import PCBDetectionDataset
from src.model import build_model, save_checkpoint
from src.utils import (
    set_seed, collate_fn, get_transforms, extract_loss_value, 
    plot_training_history, print_system_info
)


def train_one_epoch(model, dataloader, optimizer, device, grad_clip):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    ce_loss = 0.0
    bbox_loss = 0.0
    giou_loss = 0.0
    
    pbar = tqdm(dataloader, desc="Training", leave=False)
    for batch in pbar:
        pixel_values = batch["pixel_values"].to(device)
        pixel_mask = batch["pixel_mask"].to(device)
        labels = [{k: v.to(device) for k, v in t.items()} for t in batch["labels"]]

        outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)
        loss = outputs.loss
        
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        loss_dict = outputs.loss_dict
        total_loss += loss.item()
        ce_loss += extract_loss_value(loss_dict, "loss_ce")
        bbox_loss += extract_loss_value(loss_dict, "loss_bbox")
        giou_loss += extract_loss_value(loss_dict, "loss_giou")
        
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    n = len(dataloader)
    return total_loss / n, ce_loss / n, bbox_loss / n, giou_loss / n


@torch.no_grad()
def validate(model, dataloader, device):
    """Validate model"""
    model.eval()
    total_loss = 0.0
    ce_loss = 0.0
    bbox_loss = 0.0
    
    for batch in tqdm(dataloader, desc="Validation", leave=False):
        pixel_values = batch["pixel_values"].to(device)
        pixel_mask = batch["pixel_mask"].to(device)
        labels = [{k: v.to(device) for k, v in t.items()} for t in batch["labels"]]
        
        outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)
        
        loss_dict = outputs.loss_dict
        total_loss += outputs.loss.item()
        ce_loss += extract_loss_value(loss_dict, "loss_ce")
        bbox_loss += extract_loss_value(loss_dict, "loss_bbox")

    n = len(dataloader)
    return total_loss / n, ce_loss / n, bbox_loss / n


def train(config, resume_from=None):
    """Main training function
    
    Args:
        config: Configuration object
        resume_from: Path to checkpoint to resume from
    """
    print_system_info()
    set_seed(config.SEED)
    
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.CKPT_DIR, exist_ok=True)

    processor = AutoImageProcessor.from_pretrained(config.MODEL_NAME)
    
    train_transform, val_transform = get_transforms(config.IMAGE_SIZE)
    
    print("Loading dataset...")
    train_dataset = PCBDetectionDataset(config.ROOT, processor, transform=train_transform)
    val_dataset = PCBDetectionDataset(config.ROOT, processor, transform=val_transform)
    
    train_idx, val_idx, _ = train_dataset.get_splits(
        config.TRAIN_RATIO, config.VAL_RATIO, config.TEST_RATIO, config.SEED
    )
    
    train_subset = Subset(train_dataset, train_idx)
    val_subset = Subset(val_dataset, val_idx)
    
    train_loader = DataLoader(
        train_subset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )

    print("\nBuilding model...")
    model = build_model(config.MODEL_NAME, config.NUM_CLASSES, config.DEVICE)

    param_dicts = [
        {"params": [p for n, p in model.named_parameters() 
                   if "backbone" not in n and p.requires_grad]},
        {"params": [p for n, p in model.named_parameters() 
                   if "backbone" in n and p.requires_grad],
         "lr": config.LR_BACKBONE},
    ]
    
    optimizer = AdamW(
        param_dicts,
        lr=config.LR_TRANSFORMER,
        weight_decay=config.WEIGHT_DECAY
    )
    
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.EPOCHS,
        eta_min=config.MIN_LR
    )

    start_epoch = 1
    best_val_loss = float('inf')
    patience_counter = 0
    history = {"train": [], "val": []}

    if resume_from and os.path.exists(resume_from):
        print(f"\nResuming from checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from, map_location=config.DEVICE, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["val_loss"]
        print(f"Resuming from epoch {start_epoch}, best val loss: {best_val_loss:.4f}")

    print(f"\nStarting training from epoch {start_epoch} to {config.EPOCHS}")
    print("=" * 80)

    for epoch in range(start_epoch, config.EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_ce, train_bbox, train_giou = train_one_epoch(
            model, train_loader, optimizer, config.DEVICE, config.GRAD_CLIP
        )
        
        val_loss, val_ce, val_bbox = validate(model, val_loader, config.DEVICE)
        
        scheduler.step()
        
        epoch_time = time.time() - epoch_start
        lr_now = optimizer.param_groups[1]["lr"]

        history["train"].append(train_loss)
        history["val"].append(val_loss)

        print(
            f"Epoch {epoch:03d}/{config.EPOCHS} | "
            f"Train {train_loss:.4f} (ce={train_ce:.4f} bbox={train_bbox:.4f} giou={train_giou:.4f}) | "
            f"Val {val_loss:.4f} (ce={val_ce:.4f} bbox={val_bbox:.4f}) | "
            f"LR {lr_now:.2e} | {epoch_time:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(config.CKPT_DIR, "best_model.pt")
            save_checkpoint(model, epoch, best_val_loss, best_path)
            print(f"  ✅ New best val loss {best_val_loss:.4f} → {best_path}")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.PATIENCE:
                print(f"\n⏹ Early stopping after {config.PATIENCE} epochs without improvement")
                break

        if epoch % 10 == 0:
            ckpt_path = os.path.join(config.CKPT_DIR, f"epoch_{epoch:03d}.pt")
            save_checkpoint(model, epoch, val_loss, ckpt_path)
            print(f"  💾 Checkpoint saved → {ckpt_path}")

    print(f"\n✅ Training completed! Best validation loss: {best_val_loss:.4f}")
    
    plot_path = os.path.join(config.OUTPUT_DIR, "training_history.png")
    plot_training_history(history, save_path=plot_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DETR for PCB Defect Detection")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--data-root", type=str, default=None, help="Path to dataset root")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    
    args = parser.parse_args()
    
    config = Config()
    
    if args.data_root:
        config.ROOT = args.data_root
    if args.epochs:
        config.EPOCHS = args.epochs
    if args.batch_size:
        config.BATCH_SIZE = args.batch_size
    
    train(config, resume_from=args.resume)
