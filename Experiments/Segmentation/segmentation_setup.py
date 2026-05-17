"""
Bone Tumor Segmentation Training Script
========================================

This script trains segmentation models with a pretrained EfficientNet-B6 encoder
and tests three different decoder architectures: U-Net, FPN, and DeepLabV3+.

Requirements:
    pip install torch torchvision
    pip install segmentation-models-pytorch
    pip install albumentations
    pip install opencv-python
    pip install pandas numpy pillow tqdm matplotlib seaborn scikit-learn

Notes:
    - Image size set to 544 (closest to 528 that's a multiple of 32)
    - Training follows YOLO-like settings: 300 epochs, SGD optimizer, early stopping
    - Uses proper train/val/test splits from fold manifest
    - Encoder weights can be initialized from classification checkpoint
"""

import torch
import torchvision
import math
import numpy as np
import random
import pandas as pd
import os
import json
import cv2
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from PIL import Image, ImageFile
import albumentations as A
from albumentations.pytorch import ToTensorV2
from collections import Counter, defaultdict
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from datetime import datetime
from copy import deepcopy
from pathlib import Path

try:
    import segmentation_models_pytorch as smp
except ImportError:
    raise ImportError(
        "segmentation_models_pytorch not found. "
        "Install it with: pip install segmentation-models-pytorch"
    )

# =====================================
# REPRODUCIBILITY SETTINGS
# =====================================
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
print("Reproducibility settings applied ✅")

# =====================================
# PATH CONFIGURATION
# =====================================
# INPUT PATHS (Read-only - external directories)
IMAGES_FOLDER = r"/home/muhammad_jabbar/saad_data/BTXRD_extracted/BTXRD/images"
ANNOTATIONS_FOLDER = r"/home/muhammad_jabbar/saad_data/BTXRD_extracted/BTXRD/Annotations"
MANIFEST_DIR = "/home/muhammad_jabbar/saad_data/Term 251/Experiments/PhaseB/Folds/splits"

# OUTPUT PATH (Write - all outputs go here)
# This script will create its own directory structure within this path
SAVE_DIR = "./segmentation_results"  # All outputs contained in this directory

# ⚠️ IMPORTANT: Set this to your pretrained EfficientNet-B6 checkpoint path
# This should be the path to your best classification model checkpoint (.pt file)
# Example: "/path/to/efficientnet-b6_best_acc.pt"
PRETRAINED_ENCODER_PATH = "/home/muhammad_jabbar/saad_data/Term 251/Experiments/Segmentation/efficientnet_b6_best_f1.pt"

ImageFile.LOAD_TRUNCATED_IMAGES = True
ALLOWED_EXTS = (".jpg", ".jpeg", ".png")

# =====================================
# TUMOR CLASSIFICATIONS (from YOLO: nc=2 → b-tumor and m-tumor only)
# =====================================
# YOLO output shows nc=2 classes: b-tumor and m-tumor
# Background is IMPLICIT (pixels not labeled as either tumor class)
# We map all tumor types to either benign (b-tumor) or malignant (m-tumor)
TUMOR_CLASSIFICATIONS = {
    'giant cell tumor': 'benign',
    'multiple osteochondromas': 'benign',
    'osteochondroma': 'benign',
    'osteofibroma': 'benign',
    'osteosarcoma': 'malignant',
    'other bt': 'benign',
    'other mt': 'malignant',
    'simple bone cyst': 'benign',
    'synovial osteochondroma': 'benign',
}

# For segmentation: 0=background (implicit), 1=b-tumor, 2=m-tumor
# But we'll use 0-indexed classes: 0=b-tumor, 1=m-tumor for the model output
# Background will be handled implicitly
LABEL_MAP_SEG = {'benign': 0, 'malignant': 1}  # Model output classes
NUM_CLASSES_SEG = 2  # Only b-tumor and m-tumor


# =====================================
# UTILITY FUNCTIONS
# =====================================
def build_image_index(images_folder, exts=ALLOWED_EXTS):
    """Build dict: lowercase stem -> absolute path."""
    index = {}
    prefer = {ext: i for i, ext in enumerate(exts)}
    for fname in os.listdir(images_folder):
        stem, ext = os.path.splitext(fname)
        ext_l = ext.lower()
        if ext_l in exts:
            key = stem.lower()
            full = os.path.join(images_folder, fname)
            if key not in index:
                index[key] = full
            else:
                cur_ext = os.path.splitext(index[key])[1].lower()
                if prefer.get(ext_l, 999) < prefer.get(cur_ext, 999):
                    index[key] = full
    return index


def polygon_to_mask(shapes, img_height, img_width, num_classes=2):
    """
    Convert polygon annotations to multi-class mask.
    Returns mask of shape (H, W) with values:
      - 0: benign tumor (b-tumor)
      - 1: malignant tumor (m-tumor)
      - 255: background (ignore index, will be handled by loss function)
    
    Args:
        shapes: List of shape dictionaries with 'points' and 'label'
        img_height: Height of the image
        img_width: Width of the image
        num_classes: Number of tumor classes (default 2: b-tumor + m-tumor)
    
    Note: Background is implicit (255 = ignore), matching YOLO's nc=2 approach
    """
    # Initialize mask with 255 (ignore/background)
    mask = np.full((img_height, img_width), 255, dtype=np.uint8)
    
    for shape in shapes:
        if 'points' not in shape or 'label' not in shape:
            continue
            
        points = shape['points']
        label = shape.get('label', '').lower().strip()
        
        # Map label to class using TUMOR_CLASSIFICATIONS
        tumor_type = TUMOR_CLASSIFICATIONS.get(label)
        
        if tumor_type == 'benign':
            class_id = 0  # b-tumor
        elif tumor_type == 'malignant':
            class_id = 1  # m-tumor
        else:
            # Unknown label, skip
            continue
            
        # Convert points to numpy array for cv2
        # Points should be list of [x, y] coordinates
        try:
            points_array = np.array(points, dtype=np.int32)
            # Ensure points are within image bounds
            points_array[:, 0] = np.clip(points_array[:, 0], 0, img_width - 1)
            points_array[:, 1] = np.clip(points_array[:, 1], 0, img_height - 1)
            
            # Fill polygon with class_id
            cv2.fillPoly(mask, [points_array], class_id)
        except Exception as e:
            print(f"Warning: Failed to process polygon for label '{label}': {e}")
            continue
    
    return mask


# =====================================
# SEGMENTATION DATASET
# =====================================
class BoneTumorSegmentationDataset(Dataset):
    def __init__(self, split_source, images_folder, annotations_folder,
                 transform=None, verbose=False):
        self.images_folder = images_folder
        self.annotations_folder = annotations_folder
        self.transform = transform
        self.data_list = []
        self.skipped_files = []
        self.verbose = verbose
        
        self._image_index = build_image_index(self.images_folder, ALLOWED_EXTS)
        
        if isinstance(split_source, (str, os.PathLike)):
            split_df = pd.read_excel(split_source)
            image_filenames = split_df.iloc[:, 0].astype(str).tolist()
        elif isinstance(split_source, (list, tuple)):
            image_filenames = list(map(str, split_source))
        else:
            raise TypeError("split_source must be Excel path or list of filenames")
        
        self._prepare_data(image_filenames)
    
    def _resolve_image_path(self, filename):
        stem = os.path.splitext(os.path.basename(filename))[0].lower()
        return self._image_index.get(stem, None)
    
    def _prepare_data(self, image_filenames):
        for filename in image_filenames:
            image_path = self._resolve_image_path(filename)
            if image_path is None:
                self.skipped_files.append((filename, "missing_image"))
                continue
            
            stem = os.path.splitext(os.path.basename(image_path))[0]
            json_filename = stem + ".json"
            annotation_path = os.path.join(self.annotations_folder, json_filename)
            
            # For segmentation, we need mask annotations
            if os.path.exists(annotation_path):
                try:
                    with open(annotation_path, 'r') as f:
                        data = json.load(f)
                    
                    # Check if there are shapes (polygons)
                    shapes = data.get('shapes', [])
                    if not shapes:
                        if self.verbose:
                            print(f"[no_shapes] {json_filename}: no shapes in annotation → skipping")
                        self.skipped_files.append((filename, "no_shapes"))
                        continue
                    
                    self.data_list.append((image_path, annotation_path, shapes))
                    
                except (json.JSONDecodeError, KeyError) as e:
                    if self.verbose:
                        print(f"[bad_annotation] {json_filename}: {e} → skipping")
                    self.skipped_files.append((filename, f"bad_annotation:{e}"))
                    continue
            else:
                if self.verbose:
                    print(f"[no_annotation] {json_filename} not found → skipping")
                self.skipped_files.append((filename, "no_annotation"))
        
        if self.verbose and self.skipped_files:
            reasons = Counter(r.split(':', 1)[0] for _, r in self.skipped_files)
            parts = ", ".join(f"{k}={v}" for k, v in reasons.items())
            print(f"Skipped files summary: {parts}")
    
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        image_path, annotation_path, shapes = self.data_list[idx]
        
        # Load image as RGB
        try:
            with Image.open(image_path) as im:
                im = im.convert("L")  # grayscale
            g = np.array(im)
            np_img = np.repeat(g[..., None], 3, axis=2)  # (H, W, 3)
        except Exception as e:
            print(f"Warning: Failed to open {os.path.basename(image_path)} ({e}). Using blank image.")
            np_img = np.zeros((544, 544, 3), dtype=np.uint8)
        
        # Create mask from polygons
        h, w = np_img.shape[:2]
        
        try:
            mask = polygon_to_mask(shapes, h, w, num_classes=NUM_CLASSES_SEG)
        except Exception as e:
            print(f"Warning: Failed to create mask for {os.path.basename(image_path)} ({e}). Using blank mask.")
            mask = np.zeros((h, w), dtype=np.uint8)
        
        # Apply transformations
        if self.transform is not None:
            try:
                augmented = self.transform(image=np_img, mask=mask)
                image = augmented["image"]  # (C, H, W) tensor
                mask = augmented["mask"]    # (H, W) tensor
            except Exception as e:
                print(f"Warning: Transform failed for {os.path.basename(image_path)} ({e}). Using untransformed.")
                image = torch.from_numpy(np_img).permute(2, 0, 1).float() / 255.0
                mask = torch.from_numpy(mask).long()
        else:
            image = torch.from_numpy(np_img).permute(2, 0, 1).float() / 255.0
            mask = torch.from_numpy(mask).long()
        
        return image, mask


# =====================================
# AUGMENTATION TRANSFORMS
# =====================================
def train_seg_transforms(image_size=544):
    """
    Matching YOLO augmentation strategy as closely as possible.
    YOLO uses: mosaic, mixup, HSV, flips, translate, scale, etc.
    
    Note: Mosaic and mixup are complex and typically handled by YOLO's custom dataloader.
    We use standard Albumentations augmentations that approximate YOLO's approach.
    """
    return A.Compose([
        A.Resize(image_size, image_size, interpolation=cv2.INTER_AREA),
        A.HorizontalFlip(p=0.5),  # YOLO fliplr=0.5
        A.VerticalFlip(p=0.0),    # YOLO flipud=0.0
        A.Affine(
            translate_percent=(-0.1, 0.1),  # YOLO translate=0.1
            scale=(0.5, 1.5),               # YOLO scale=0.5
            rotate=0.0,                     # YOLO degrees=0.0
            shear=0.0,                      # YOLO shear=0.0
            p=0.5
        ),
        A.HueSaturationValue(
            hue_shift_limit=int(0.015 * 179),    # YOLO hsv_h=0.015 (OpenCV hue is 0-179)
            sat_shift_limit=int(0.7 * 255),      # YOLO hsv_s=0.7
            val_shift_limit=int(0.4 * 255),      # YOLO hsv_v=0.4
            p=0.9  # Apply color jitter frequently like YOLO
        ),
        A.GaussianBlur(blur_limit=(3, 7), p=0.1),
        A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ToTensorV2(),
    ])


def val_seg_transforms(image_size=544):
    """
    Validation transforms - resize and normalize only.
    
    Note: Normalization uses mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)
          This MUST match the normalization used during classification training!
    """
    return A.Compose([
        A.Resize(image_size, image_size, interpolation=cv2.INTER_AREA),
        A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ToTensorV2(),
    ])


# =====================================
# SEGMENTATION METRICS
# =====================================
def calculate_iou(pred, target, num_classes=2, ignore_index=255, smooth=1e-6):
    """
    Calculate IoU per class (only for tumor classes, background ignored).
    
    Args:
        pred: Predicted mask (flattened or N-D)
        target: Ground truth mask (flattened or N-D)
        num_classes: Number of tumor classes (2: b-tumor, m-tumor)
        ignore_index: Index to ignore (255 for background)
        smooth: Smoothing factor to avoid division by zero
    
    Returns:
        List of IoU values per class [b-tumor, m-tumor]
    """
    ious = []
    pred = pred.view(-1)
    target = target.view(-1)
    
    # Create mask for valid pixels (not background)
    valid_mask = target != ignore_index
    
    for cls in range(num_classes):
        # Only consider valid pixels
        pred_cls = (pred == cls) & valid_mask
        target_cls = (target == cls) & valid_mask
        
        intersection = (pred_cls & target_cls).sum().float()
        union = (pred_cls | target_cls).sum().float()
        
        iou = (intersection + smooth) / (union + smooth)
        ious.append(iou.item())
    
    return ious


def calculate_dice(pred, target, num_classes=2, ignore_index=255, smooth=1e-6):
    """
    Calculate Dice coefficient per class (only for tumor classes, background ignored).
    
    Args:
        pred: Predicted mask (flattened or N-D)
        target: Ground truth mask (flattened or N-D)
        num_classes: Number of tumor classes (2: b-tumor, m-tumor)
        ignore_index: Index to ignore (255 for background)
        smooth: Smoothing factor to avoid division by zero
    
    Returns:
        List of Dice values per class [b-tumor, m-tumor]
    """
    dices = []
    pred = pred.view(-1)
    target = target.view(-1)
    
    # Create mask for valid pixels (not background)
    valid_mask = target != ignore_index
    
    for cls in range(num_classes):
        # Only consider valid pixels
        pred_cls = (pred == cls) & valid_mask
        target_cls = (target == cls) & valid_mask
        
        intersection = (pred_cls & target_cls).sum().float()
        dice = (2. * intersection + smooth) / (pred_cls.sum() + target_cls.sum() + smooth)
        dices.append(dice.item())
    
    return dices


# =====================================
# SEGMENTATION MODELS
# =====================================
def get_segmentation_model(decoder_name, encoder_name="efficientnet-b6", 
                          num_classes=2, pretrained_encoder_path=None):
    """
    Create segmentation model with specified decoder.
    
    Args:
        decoder_name: "unet", "fpn", "deeplabv3plus"
        encoder_name: backbone encoder
        num_classes: number of segmentation classes (2: b-tumor, m-tumor only)
        pretrained_encoder_path: path to pretrained encoder weights
    
    Note: Background is handled implicitly (ignore_index=255), matching YOLO nc=2
    """
    # Always start with ImageNet weights, then optionally override with custom weights
    encoder_weights = "imagenet"
    
    if decoder_name.lower() == "unet":
        model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=num_classes,
        )
    elif decoder_name.lower() == "fpn":
        model = smp.FPN(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=num_classes,
        )
    elif decoder_name.lower() == "deeplabv3plus" or decoder_name.lower() == "deeplabv3+":
        model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=num_classes,
        )
    else:
        raise ValueError(f"Unknown decoder: {decoder_name}")
    
    # Load pretrained encoder if provided
    if pretrained_encoder_path is not None and os.path.exists(pretrained_encoder_path):
        print(f"Loading pretrained encoder from: {pretrained_encoder_path}")
        try:
            checkpoint = torch.load(pretrained_encoder_path, map_location='cpu')
            
            # Extract encoder weights from classification checkpoint
            if 'model_state_dict' in checkpoint:
                cls_state_dict = checkpoint['model_state_dict']
            else:
                cls_state_dict = checkpoint
            
            # Get current segmentation model state
            seg_state_dict = model.state_dict()
            
            # Map classification encoder weights to segmentation encoder
            # The smp library uses "encoder." prefix for encoder layers
            loaded_count = 0
            for seg_key in seg_state_dict.keys():
                if seg_key.startswith('encoder.'):
                    # Remove 'encoder.' prefix to match classification keys
                    cls_key = seg_key.replace('encoder.', '', 1)
                    
                    if cls_key in cls_state_dict:
                        # Check shape compatibility
                        if seg_state_dict[seg_key].shape == cls_state_dict[cls_key].shape:
                            seg_state_dict[seg_key] = cls_state_dict[cls_key]
                            loaded_count += 1
            
            # Load the updated state dict
            model.load_state_dict(seg_state_dict)
            print(f"✓ Loaded {loaded_count} encoder parameters from classification checkpoint")
            
            if loaded_count == 0:
                print("⚠️ WARNING: No weights were loaded from checkpoint!")
                print("   Falling back to ImageNet pretrained encoder")
                
        except Exception as e:
            print(f"⚠️ Warning: Failed to load pretrained encoder: {e}")
            print("   Continuing with ImageNet pretrained encoder...")
    
    return model


# =====================================
# COMBINED LOSS (Dice + BCE with ignore_index)
# =====================================
class DiceBCELoss(nn.Module):
    """
    Combined Dice and Cross-Entropy loss with ignore_index for background.
    Matches YOLO's approach where background is implicit.
    """
    def __init__(self, weight_dice=0.5, weight_bce=0.5, smooth=1e-6, ignore_index=255):
        super().__init__()
        self.weight_dice = weight_dice
        self.weight_bce = weight_bce
        self.smooth = smooth
        self.ignore_index = ignore_index
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
    
    def forward(self, pred, target):
        # CrossEntropy loss (handles ignore_index automatically)
        ce_loss = self.ce(pred, target)
        
        # Dice loss (only for non-ignored pixels)
        pred_softmax = F.softmax(pred, dim=1)
        
        # Mask out ignored pixels
        valid_mask = (target != self.ignore_index).unsqueeze(1)  # (B, 1, H, W)
        
        # Create one-hot encoding only for valid classes (0 and 1)
        target_clamped = target.clone()
        target_clamped[target == self.ignore_index] = 0  # Temporary, will be masked out
        target_one_hot = F.one_hot(target_clamped, num_classes=pred.shape[1]).permute(0, 3, 1, 2).float()
        
        # Apply mask
        pred_softmax = pred_softmax * valid_mask
        target_one_hot = target_one_hot * valid_mask
        
        intersection = (pred_softmax * target_one_hot).sum(dim=(0, 2, 3))
        union = pred_softmax.sum(dim=(0, 2, 3)) + target_one_hot.sum(dim=(0, 2, 3))
        
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice.mean()
        
        return self.weight_bce * ce_loss + self.weight_dice * dice_loss


# =====================================
# TRAINING FUNCTIONS
# =====================================
def train_one_epoch_seg(model, train_loader, criterion, optimizer, device, scaler=None):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    all_ious = []
    all_dices = []
    
    loop = tqdm(train_loader, desc="🔄 Training", leave=False, dynamic_ncols=True)
    
    for images, masks in loop:
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad(set_to_none=True)
        
        with torch.amp.autocast(device_type="cuda", enabled=torch.cuda.is_available()):
            outputs = model(images)
            loss = criterion(outputs, masks)
        
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        
        # Calculate metrics (only on tumor pixels, background ignored)
        preds = torch.argmax(outputs, dim=1)
        ious = calculate_iou(preds, masks, num_classes=NUM_CLASSES_SEG, ignore_index=255)
        dices = calculate_dice(preds, masks, num_classes=NUM_CLASSES_SEG, ignore_index=255)
        
        all_ious.append(ious)
        all_dices.append(dices)
        
        # Show mean IoU for tumor classes (b-tumor and m-tumor)
        tumor_iou = np.mean(ious)  # Both classes
        loop.set_postfix(loss=loss.item(), tumor_iou=tumor_iou)
    
    epoch_loss = running_loss / len(train_loader.dataset)
    mean_iou = np.mean([np.mean(iou) for iou in all_ious])  # Mean across both tumor classes
    mean_dice = np.mean([np.mean(dice) for dice in all_dices])
    
    return epoch_loss, mean_iou, mean_dice


def validate_model_seg(model, val_loader, criterion, device, num_classes=2):
    """
    Validate segmentation model.
    Returns metrics matching YOLO format with separate b-tumor and m-tumor scores.
    """
    model.eval()
    running_loss = 0.0
    all_ious = []
    all_dices = []
    
    with torch.no_grad():
        for images, masks in tqdm(val_loader, desc="Validating", leave=False, dynamic_ncols=True):
            images = images.to(device)
            masks = masks.to(device)
            
            with torch.amp.autocast(device_type="cuda", enabled=torch.cuda.is_available()):
                outputs = model(images)
                loss = criterion(outputs, masks)
            
            running_loss += loss.item() * images.size(0)
            
            preds = torch.argmax(outputs, dim=1)
            ious = calculate_iou(preds, masks, num_classes=num_classes, ignore_index=255)
            dices = calculate_dice(preds, masks, num_classes=num_classes, ignore_index=255)
            
            all_ious.append(ious)
            all_dices.append(dices)
    
    avg_loss = running_loss / len(val_loader.dataset)
    
    # Per-class metrics
    iou_per_class = np.mean(all_ious, axis=0)  # [b-tumor, m-tumor]
    dice_per_class = np.mean(all_dices, axis=0)
    
    # Mean IoU and Dice (mean of both tumor classes)
    mean_iou = np.mean(iou_per_class)
    mean_dice = np.mean(dice_per_class)
    
    # YOLO-style output format
    metrics = {
        "val_loss": avg_loss,
        "val_mean_iou": mean_iou,
        "val_mean_dice": mean_dice,
        "val_iou_per_class": iou_per_class.tolist(),
        "val_dice_per_class": dice_per_class.tolist(),
        # YOLO-style class-specific metrics (no background)
        "val_iou_b_tumor": float(iou_per_class[0]),
        "val_iou_m_tumor": float(iou_per_class[1]),
        "val_dice_b_tumor": float(dice_per_class[0]),
        "val_dice_m_tumor": float(dice_per_class[1]),
    }
    
    return metrics


# =====================================
# MAIN TRAINING LOOP
# =====================================
def train_segmentation_model(
    decoder_name: str,
    encoder_name: str = "efficientnet-b6",
    save_dir: str = SAVE_DIR,
    train_split_xlsx=None,
    val_split_xlsx=None,
    test_split_xlsx=None,
    images_folder=None,
    annotations_folder=None,
    batch_size: int = 16,
    num_workers: int = 4,
    image_size: int = 544,  # Changed to 544 (closest to 528, multiple of 32)
    epochs: int = 300,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    momentum: float = 0.937,
    pretrained_encoder_path: str = None,
    device: str = None,
    early_stop: bool = True,
    es_patience: int = 100,
    seeds: list = None,
):
    """
    Train a segmentation model.
    
    Matches YOLO training settings:
    - Image size: 544 (closest to 528 that's multiple of 32)
      Note: EfficientNet-B6 was trained on 528, but segmentation requires multiple of 32
    - Epochs: 300
    - Batch: 16
    - Optimizer: SGD with lr=0.01, momentum=0.937
    - Early stopping patience: 100
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seeds = seeds or [42]
    
    # Validate image size is multiple of 32 (required for segmentation models)
    if image_size % 32 != 0:
        print(f"⚠️ WARNING: image_size={image_size} is not a multiple of 32!")
        new_size = ((image_size + 31) // 32) * 32
        print(f"   Adjusting to {new_size}")
        image_size = new_size
    
    safe_decoder = decoder_name.lower().replace("+", "plus")
    model_dir = os.path.join(save_dir, f"{encoder_name}_{safe_decoder}", f"img{image_size}")
    os.makedirs(model_dir, exist_ok=True)
    
    results = []
    
    for seed in seeds:
        print(f"\n{'='*100}")
        print(f"Training {decoder_name} decoder with {encoder_name} encoder | Seed: {seed}")
        print(f"{'='*100}")
        
        # Set seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        
        # Create datasets
        train_tfms = train_seg_transforms(image_size=image_size)
        val_tfms = val_seg_transforms(image_size=image_size)
        
        train_ds = BoneTumorSegmentationDataset(
            train_split_xlsx, images_folder, annotations_folder,
            transform=train_tfms, verbose=True
        )
        val_ds = BoneTumorSegmentationDataset(
            val_split_xlsx, images_folder, annotations_folder,
            transform=val_tfms, verbose=True
        )
        
        print(f"\nDataset sizes: train={len(train_ds)}, val={len(val_ds)}")
        
        # Create data loaders
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True, persistent_workers=True
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True, persistent_workers=True
        )
        
        # Create model
        model = get_segmentation_model(
            decoder_name, encoder_name, NUM_CLASSES_SEG, pretrained_encoder_path
        ).to(device)
        
        # Loss and optimizer (matching YOLO settings)
        criterion = DiceBCELoss(weight_dice=0.5, weight_bce=0.5)
        optimizer = optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=True
        )
        
        # Learning rate scheduler (matching YOLO's ReduceLROnPlateau behavior)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5
        )
        
        scaler = GradScaler(enabled=torch.cuda.is_available())
        
        # Training history
        history = {
            "epoch": [],
            "train_loss": [],
            "train_iou": [],
            "train_dice": [],
            "val_loss": [],
            "val_iou": [],
            "val_dice": [],
            "lr": [],
        }
        
        best_iou = -float("inf")
        best_state = None
        epochs_no_improve = 0
        
        seed_dir = os.path.join(model_dir, f"seed{seed}")
        os.makedirs(seed_dir, exist_ok=True)
        
        best_path = os.path.join(seed_dir, f"{safe_decoder}_best.pt")
        last_path = os.path.join(seed_dir, f"{safe_decoder}_last.pt")
        
        # Training loop
        for epoch in range(1, epochs + 1):
            print(f"\n===== Epoch {epoch}/{epochs} =====")
            
            train_loss, train_iou, train_dice = train_one_epoch_seg(
                model, train_loader, criterion, optimizer, device, scaler
            )
            
            val_metrics = validate_model_seg(
                model, val_loader, criterion, device, NUM_CLASSES_SEG
            )
            
            current_lr = optimizer.param_groups[0]['lr']
            
            print(f"Train: loss={train_loss:.4f} iou={train_iou:.4f} dice={train_dice:.4f}")
            print(f"Val: loss={val_metrics['val_loss']:.4f} iou={val_metrics['val_mean_iou']:.4f} dice={val_metrics['val_mean_dice']:.4f}")
            print(f"  Per-class IoU - B-tumor: {val_metrics['val_iou_b_tumor']:.4f}, "
                  f"M-tumor: {val_metrics['val_iou_m_tumor']:.4f}")
            print(f"LR: {current_lr:.6f}")
            
            # Update history
            history["epoch"].append(epoch)
            history["train_loss"].append(train_loss)
            history["train_iou"].append(train_iou)
            history["train_dice"].append(train_dice)
            history["val_loss"].append(val_metrics["val_loss"])
            history["val_iou"].append(val_metrics["val_mean_iou"])
            history["val_dice"].append(val_metrics["val_mean_dice"])
            history["lr"].append(current_lr)
            
            # Scheduler step
            scheduler.step(val_metrics["val_mean_iou"])
            
            # Save best model
            if val_metrics["val_mean_iou"] > best_iou:
                best_iou = val_metrics["val_mean_iou"]
                best_state = deepcopy(model.state_dict())
                epochs_no_improve = 0
                
                torch.save({
                    "model_state_dict": best_state,
                    "decoder": decoder_name,
                    "encoder": encoder_name,
                    "epoch": epoch,
                    "val_iou": best_iou,
                    "val_metrics": val_metrics,
                    "seed": seed,
                }, best_path)
                
                print(f"✓ Saved best model (IoU: {best_iou:.4f})")
            else:
                epochs_no_improve += 1
            
            # Save last model
            torch.save({
                "model_state_dict": model.state_dict(),
                "decoder": decoder_name,
                "encoder": encoder_name,
                "epoch": epoch,
                "val_metrics": val_metrics,
                "seed": seed,
            }, last_path)
            
            # Early stopping
            if early_stop and epochs_no_improve >= es_patience:
                print(f"\nEarly stopping at epoch {epoch} (no improvement for {es_patience} epochs)")
                break
        
        # Save history
        history_path = os.path.join(seed_dir, f"{safe_decoder}_history.json")
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        
        # Load best model for testing
        if best_state is not None:
            model.load_state_dict(best_state)
        
        # Test evaluation
        test_metrics = None  # Initialize to None
        if test_split_xlsx is not None and len(test_split_xlsx) > 0:
            print("\n===== Test Evaluation =====")
            try:
                test_ds = BoneTumorSegmentationDataset(
                    test_split_xlsx, images_folder, annotations_folder,
                    transform=val_tfms, verbose=True
                )
                
                if len(test_ds) == 0:
                    print("⚠️ Warning: Test dataset is empty. Skipping test evaluation.")
                else:
                    test_loader = DataLoader(
                        test_ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True
                    )
                    
                    test_metrics = validate_model_seg(
                        model, test_loader, criterion, device, NUM_CLASSES_SEG
                    )
                    
                    print(f"Test: loss={test_metrics['val_loss']:.4f} iou={test_metrics['val_mean_iou']:.4f} dice={test_metrics['val_mean_dice']:.4f}")
                    print(f"  Per-class IoU - B-tumor: {test_metrics['val_iou_b_tumor']:.4f}, "
                          f"M-tumor: {test_metrics['val_iou_m_tumor']:.4f}")
                    
                    # Save test results
                    test_results_path = os.path.join(seed_dir, f"{safe_decoder}_test_results.json")
                    with open(test_results_path, 'w') as f:
                        json.dump(test_metrics, f, indent=2)
            except Exception as e:
                print(f"⚠️ Warning: Test evaluation failed: {e}")
                test_metrics = None
        
        results.append({
            "seed": seed,
            "best_val_iou": best_iou,
            "best_val_metrics": val_metrics,
            "test_metrics": test_metrics,  # May be None if test set not available
        })
        
        # Cleanup
        del model, optimizer, scheduler, train_loader, val_loader
        if 'test_loader' in locals():
            del test_loader
        torch.cuda.empty_cache()
    
    return results


