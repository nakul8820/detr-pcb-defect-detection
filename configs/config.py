import torch


class Config:
    """Configuration for DETR PCB Defect Detection"""
    
    ROOT = "data/PCB_DATASET"
    OUTPUT_DIR = "outputs"
    CKPT_DIR = "checkpoints"

    MODEL_NAME = "SenseTime/deformable-detr"
    NUM_CLASSES = 6
    IMAGE_SIZE = 800

    EPOCHS = 50
    BATCH_SIZE = 4
    SEED = 42

    LR_BACKBONE = 1e-5
    LR_TRANSFORMER = 1e-4
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP = 0.1
    MIN_LR = 1e-6

    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.20
    TEST_RATIO = 0.10
    PATIENCE = 10

    DEVICE = (
        "cuda" if torch.cuda.is_available() else
        "cpu"
    )

    @property
    def PIN_MEMORY(self):
        return self.DEVICE == "cuda"

    @property
    def NUM_WORKERS(self):
        return 4 if self.DEVICE == "cuda" else 0


DEFECT_CLASSES = [
    'missing_hole',
    'mouse_bite',
    'open_circuit',
    'short',
    'spur',
    'spurious_copper',
]

COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"]

#"mps" if torch.backends.mps.is_available() else