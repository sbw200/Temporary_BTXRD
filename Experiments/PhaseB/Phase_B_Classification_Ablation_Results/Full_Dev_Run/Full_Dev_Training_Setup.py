
# %%

# This optimizes accuracy, not f1 score

# !pip install torch torchvision pandas numpy matplotlib scikit-learn opencv-python seaborn tqdm

# %%
# 📌 Import Required Libraries
import torch
import torchvision
import math
import numpy as np
import random
import random
import pandas as pd
import os
import json
import cv2
import sys, platform
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torch.nn as nn
import torch.optim as optim
from PIL import Image, ImageFile, ImageOps
import torch
import torchvision.transforms.functional as TF
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from collections import Counter, defaultdict
from collections.abc import Sequence
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from datetime import datetime
from copy import deepcopy

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models


from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)
import numpy as np
from sklearn.metrics import precision_recall_fscore_support


# %%
# 📌 Step 1: Reproducibility Settings
# To ensure consistent results, all randomness is controlled before any data loading, preprocessing, or model training.

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# Ensure deterministic behavior in PyTorch
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

print("Reproducibility settings applied ✅")

# %%
# 📌 Define paths
IMAGES_FOLDER = r"/home/muhammad_jabbar/saad_data/BTXRD_extracted/BTXRD/images"
ANNOTATIONS_FOLDER = r"/home/muhammad_jabbar/saad_data/BTXRD_extracted/BTXRD/Annotations"
TRAIN_SPLIT_XLSX = r"/home/muhammad_jabbar/saad_data/train.xlsx"
TEST_SPLIT_XLSX = r"/home/muhammad_jabbar/saad_data/val.xlsx"

ImageFile.LOAD_TRUNCATED_IMAGES = True  # tolerate slightly broken JPEGs
ALLOWED_EXTS = (".jpg", ".jpeg", ".png")

# %%
def pil_rgb_tensor(image_path):
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        return transforms.functional.pil_to_tensor(im)  # uint8 CxHxW
    

def build_image_index(images_folder, exts=ALLOWED_EXTS):
    """
    Build a dict: lowercase stem -> absolute path that exists.
    If duplicates exist (same stem with different ext), prefer a stable order.
    """
    index = {}
    prefer = {ext: i for i, ext in enumerate(exts)}  # .jpg preferred over .jpeg over .png (given ALLOWED_EXTS order)
    for fname in os.listdir(images_folder):
        stem, ext = os.path.splitext(fname)
        ext_l = ext.lower()
        if ext_l in exts:
            key = stem.lower()
            full = os.path.join(images_folder, fname)
            # keep the one with the "best" extension by preference
            if key not in index:
                index[key] = full
            else:
                cur_ext = os.path.splitext(index[key])[1].lower()
                if prefer.get(ext_l, 999) < prefer.get(cur_ext, 999):
                    index[key] = full
    return index

# %%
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


def get_tumor_classification(tumor_label: str) -> str:
    # Use .get() to return 'unknown' if the label is not in the dictionary.
    return TUMOR_CLASSIFICATIONS.get(tumor_label, 'unknown')


# Create a mapping for the final classification labels to integers.
LABEL_MAP = {'no_tumor': 0, 'benign': 1, 'malignant': 2}


ImageFile.LOAD_TRUNCATED_IMAGES = True
ALLOWED_EXTS = (".jpg", ".jpeg", ".png")


class BoneTumorDataset(Dataset):
    def __init__(self, split_source, images_folder, annotations_folder,
                 transform=None, return_tumor_name=False, verbose=False):
        self.images_folder = images_folder
        self.annotations_folder = annotations_folder
        self.transform = transform
        self.return_tumor_name = return_tumor_name
        self.data_list = []
        self.tumor_names = []
        self.skipped_files = []
        self.verbose = verbose

        self._image_index = build_image_index(self.images_folder, ALLOWED_EXTS)

        from collections import Counter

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
                # (optional) print immediately; you already summarize at the end
                # print(f"[missing_image] Could not resolve image by stem for '{filename}', skipping.")
                continue

            stem = os.path.splitext(os.path.basename(image_path))[0]
            json_filename = stem + ".json"
            annotation_path = os.path.join(self.annotations_folder, json_filename)

            # default
            label = 'no_tumor'
            tumor_name = 'no_tumor'

            if os.path.exists(annotation_path):
                try:
                    with open(annotation_path, 'r') as f:
                        data = json.load(f)
                    tumor_labels = [s.get('label') for s in data.get('shapes', []) if 'label' in s and s.get('label')]
                    if not tumor_labels:
                            if self.verbose:
                                # explicit default: no labels found inside JSON
                                print(f"[no_label_in_json] {json_filename}: no 'label' entries in 'shapes' → defaulting to 'no_tumor'.")
                    else:
                        tumor_name = tumor_labels[0]
                        classification = get_tumor_classification(tumor_name)
                        if classification == 'unknown':
                            if self.verbose:
                                # explicit default: label not in taxonomy
                                print(f"[unknown_label] {json_filename}: label '{tumor_name}' not in taxonomy → skipping sample.")
                            # Fix 1
                            self.skipped_files.append((filename, f"unknown_label:{tumor_name}"))
                            continue
                        else:
                            label = classification
                except (json.JSONDecodeError, KeyError) as e:
                    if self.verbose:
                        # explicit default: bad/malformed JSON
                        print(f"[bad_annotation] {json_filename}: {e} → skipping sample.")
                    # Second fix
                    self.skipped_files.append((filename, f"bad_annotation:{e}"))
                    continue
            else:
                if self.verbose:
                    # explicit default: no annotation file present
                    print(f"[no_annotation] {json_filename} not found → defaulting to 'no_tumor'.")

            label_id = LABEL_MAP[label]
            self.data_list.append((image_path, label_id))
            self.tumor_names.append(tumor_name)

        if self.verbose and self.skipped_files:
            reasons = Counter(r.split(':', 1)[0] for _, r in self.skipped_files)
            parts = ", ".join(f"{k}={v}" for k, v in reasons.items())
            example_fn, example_reason = self.skipped_files[0]
            print(f"Skipped files summary: {parts}. Example: {example_fn} ({example_reason})")

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        image_path, label_id = self.data_list[idx]
        tumor_name = self.tumor_names[idx]

        # Load as PIL (grayscale content), then expand to 3 channels once (H,W,3)
        try:
            with Image.open(image_path) as im:
                im = im.convert("L")  # force grayscale content
            g = np.array(im)        # (H, W), uint8
            np_img = np.repeat(g[..., None], 3, axis=2)  # -> (H, W, 3), uint8
        except Exception as e:
            print(f"Warning: Failed to open {os.path.basename(image_path)} ({e}). Returning blank RGB.")
            np_img = np.zeros((64, 64, 3), dtype=np.uint8)

        if self.transform is not None:
            out = self.transform(image=np_img)   # Albumentations dict API
            image = out["image"]                 # torch.FloatTensor [C,H,W] after ToTensorV2
        else:
            image = torch.from_numpy(np_img).permute(2, 0, 1).float() / 255.0

        return (image, label_id, tumor_name) if self.return_tumor_name else (image, label_id)


# %%
def ensure_pil(img):
    if isinstance(img, Image.Image):
        return img
    if isinstance(img, torch.Tensor):
        return TF.to_pil_image(img)  # use TF, not F
    raise TypeError(f"Expected PIL or Tensor, got {type(img)}")


def train_transformations(image_size=32, mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5), *, use_clahe=False):
    steps = [
        A.Resize(image_size, image_size, interpolation=cv2.INTER_AREA),
    ]
    if use_clahe:
        # deterministic: fixed clip_limit and p=1.0, before any random ops
        steps.append(A.CLAHE(clip_limit=2.5, tile_grid_size=(8, 8), p=1.0))

    steps += [
        A.HorizontalFlip(p=0.5),
        A.Affine(
            translate_percent=(-0.05, 0.05),
            scale=(0.95, 1.05),
            rotate=(-10, 10),
            shear=(0.0, 0.0),
            p=1.0
        ),
        A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.1, 1.0), p=0.3),
        A.RandomGamma(gamma_limit=(90, 110), p=0.5),
        A.ElasticTransform(alpha=2, sigma=8, p=0.2),
        A.Normalize(mean=mean, std=std, max_pixel_value=255.0),
        ToTensorV2(),
    ]
    return A.Compose(steps)



def test_transformations(image_size=512, mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5), *, use_clahe=False):
    steps = [
        A.Resize(image_size, image_size, interpolation=cv2.INTER_AREA),
    ]
    if use_clahe:
        steps.append(A.CLAHE(clip_limit=2.5, tile_grid_size=(8, 8), p=1.0))
    steps += [
        A.Normalize(mean=mean, std=std, max_pixel_value=255.0),
        ToTensorV2(),
    ]
    return A.Compose(steps)

# %%
# List of (model name, weights enum)
model_list = [
    ("ResNet152", models.ResNet152_Weights.DEFAULT),
    ("efficientnet_v2_M", models.EfficientNet_V2_M_Weights.IMAGENET1K_V1),
    ("efficientnet_v2_L", models.EfficientNet_V2_L_Weights.IMAGENET1K_V1),
    ("efficientnet_b5", models.EfficientNet_B5_Weights.DEFAULT),
    ("efficientnet_b6", models.EfficientNet_B6_Weights.DEFAULT),
    ("efficientnet_b7", models.EfficientNet_B7_Weights.DEFAULT),
    ("ConvNeXt_Large", models.ConvNeXt_Large_Weights.DEFAULT),
    ("Swin_V2_B", models.Swin_V2_B_Weights.IMAGENET1K_V1),
    ("MaxVit_T", models.MaxVit_T_Weights.IMAGENET1K_V1),
    ("MobileNet_V3_Large", models.MobileNet_V3_Large_Weights.DEFAULT),
]

# for name, weights in model_list:
#     tfms = weights.transforms()
#     print(f"--- {name} ---")
#     print(" Mean:", tfms.mean)
#     print(" Std:", tfms.std)
#     print(" Image size:", tfms.crop_size)
#     print()

# %%
def get_model(model_name, num_classes, pretrained=True):
    if model_name == "ResNet152":
        model = models.resnet152(weights=models.ResNet152_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == "efficientnet_v2_M":
        model = models.efficientnet_v2_m(weights=models.EfficientNet_V2_M_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif model_name == "efficientnet_v2_L":
        model = models.efficientnet_v2_l(weights=models.EfficientNet_V2_L_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif model_name == "efficientnet_b5":
        model = models.efficientnet_b5(weights=models.EfficientNet_B5_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif model_name == "efficientnet_b6":
        model = models.efficientnet_b6(weights=models.EfficientNet_B6_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif model_name == "efficientnet_b7":
        model = models.efficientnet_b7(weights=models.EfficientNet_B7_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif model_name == "ConvNeXt_Large":
        model = models.convnext_large(weights=models.ConvNeXt_Large_Weights.DEFAULT if pretrained else None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)

    elif model_name == "Swin_V2_B":
        model = models.swin_v2_b(weights=models.Swin_V2_B_Weights.IMAGENET1K_V1 if pretrained else None)
        model.head = nn.Linear(model.head.in_features, num_classes)

    elif model_name == "MaxVit_T":
        model = models.maxvit_t(weights=models.MaxVit_T_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)

    elif model_name == "MobileNet_V3_Large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

    else:
        raise ValueError(f"Invalid model name: {model_name}")

    return model

# %%
def validate_model(model, dataloader, criterion, device, num_classes=3):
    from sklearn.metrics import precision_recall_curve, average_precision_score

    model.eval()
    running_loss, total = 0.0, 0
    all_probs, all_preds, all_labels, all_tumor_names = [], [], [], []

    # stable order when val_loader was created with shuffle=False
    try:
        val_ids = [os.path.basename(p) for (p, _) in getattr(dataloader.dataset, "data_list", [])]
    except Exception:
        val_ids = [f"idx_{i}" for i in range(len(dataloader.dataset))]

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating", leave=False, dynamic_ncols=True):
            images, labels, tumor_names = batch
            images, labels = images.to(device), labels.to(device)

            with torch.amp.autocast(device_type="cuda", enabled=torch.cuda.is_available()):
                logits = model(images)
                loss = criterion(logits, labels)

            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            running_loss += loss.item() * images.size(0)
            total += images.size(0)

            all_probs.append(probs.cpu())
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_tumor_names.extend(tumor_names)

    all_probs  = torch.cat(all_probs).numpy()
    all_preds  = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    avg_loss = running_loss / max(total, 1)
    acc      = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')

    labels_vec = list(range(num_classes))
    per_f1 = f1_score(all_labels, all_preds, average=None, labels=labels_vec, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds, labels=labels_vec)

    # precision & recall (macro / weighted / per-class)
    p_macro, r_macro, _, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)
    p_weighted, r_weighted, _, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted', zero_division=0)
    p_per, r_per, _, support = precision_recall_fscore_support(all_labels, all_preds, average=None, zero_division=0, labels=labels_vec)
    p_micro, r_micro, _, _ = precision_recall_fscore_support(all_labels, all_preds, average='micro', zero_division=0)

    acc_per_class_true = r_per.copy()

    try:
        auroc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
    except ValueError:
        auroc = None

    # ---------- NEW: PR curves & AUPRC (one-vs-rest), + macro curve ----------
    # AP per class
    ap_per = []
    pr_prec_interp = []
    pr_recall_grid = np.linspace(0.0, 1.0, 1001)
    for c in range(num_classes):
        y_true_c = (all_labels == c).astype(int)
        y_score_c = all_probs[:, c]
        # per-class precision-recall curve
        prec_c, rec_c, _ = precision_recall_curve(y_true_c, y_score_c)
        # AP (average precision) for this class
        ap_c = average_precision_score(y_true_c, y_score_c)
        ap_per.append(float(ap_c))
        # ensure recall ascending for interpolation
        order = np.argsort(rec_c)
        rec_c_sorted = rec_c[order]
        prec_c_sorted = prec_c[order]
        # interpolate precision over the common recall grid
        prec_interp = np.interp(pr_recall_grid, rec_c_sorted, prec_c_sorted, left=prec_c_sorted[0], right=prec_c_sorted[-1])
        pr_prec_interp.append(prec_interp.tolist())

    ap_macro = float(np.mean(ap_per)) if len(ap_per) > 0 else float("nan")
    # macro precision at each recall grid point
    pr_macro_precision = (np.mean(np.array(pr_prec_interp, dtype=float), axis=0)).tolist()

    metrics = {
        "val_loss": avg_loss,
        "val_acc": acc,
        "val_macro_f1": macro_f1,
        "val_f1_per_class": per_f1.tolist(),
        "val_confusion_matrix": cm,
        "val_auroc": auroc,
        "val_precision_macro": float(p_macro),
        "val_recall_macro": float(r_macro),
        "val_precision_weighted": float(p_weighted),
        "val_recall_weighted": float(r_weighted),
        "val_precision_micro": float(p_micro),
        "val_recall_micro": float(r_micro),
        "val_precision_per_class": p_per.tolist(),
        "val_recall_per_class": r_per.tolist(),
        "val_support_per_class": support.tolist(),
        "val_acc_per_class": acc_per_class_true.tolist(),
        # NEW:
        "val_ap_macro": ap_macro,
        "val_ap_per_class": ap_per,  # [AP_c0, AP_c1, AP_c2]
        "val_pr_macro_recall": pr_recall_grid.tolist(),
        "val_pr_macro_precision": pr_macro_precision,
        "val_pr_precision_per_class": pr_prec_interp,  # list of lists aligned to recall grid
    }

    predictions = {
        "image_ids": val_ids,
        "probs": all_probs,
        "preds": all_preds,
        "labels": all_labels,
        "tumor_names": all_tumor_names
    }
    return metrics, predictions


# %%
def train_one_epoch(model, train_loader, criterion, optimizer, device, scaler=None):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []

    # one bar that auto-hides after completion
    loop = tqdm(train_loader, desc="🔄 Training", leave=False, dynamic_ncols=True)

    for images, labels, _ in loop:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=torch.cuda.is_available()): # Mixed precision
            outputs = model(images)
            loss = criterion(outputs, labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)

        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        loop.set_postfix(loss=loss.item())

    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1  = f1_score(all_labels, all_preds, average='macro')
    return epoch_loss, epoch_acc, epoch_f1

def plot_history(history, save_path=None, show=True):
    epochs = np.array(history["epoch"], dtype=int)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Loss
    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"],   label="val")
    ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend()

    # Accuracy
    ax2.plot(epochs, history["train_acc"], label="train")
    ax2.plot(epochs, history["val_acc"],   label="val")
    ax2.set_title("Accuracy"); ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.legend()

    # Macro F1
    ax3.plot(epochs, history["train_macro_f1"], label="train")
    ax3.plot(epochs, history["val_macro_f1"],   label="val")
    ax3.set_title("Macro F1"); ax3.set_xlabel("Epoch"); ax3.set_ylabel("F1"); ax3.legend()

    # AUROC (val only; may contain None)
    auroc_list = history.get("val_auroc", [])
    auroc_arr = np.array([np.nan if (a is None) else float(a) for a in auroc_list], dtype=float)

    if np.isfinite(auroc_arr).any():   # at least one valid AUROC value
        ax4.plot(epochs, auroc_arr, label="val")  # matplotlib skips NaNs (gaps)
        ax4.legend()
    else:
        ax4.text(0.5, 0.5, "AUROC N/A", ha="center", va="center", transform=ax4.transAxes)

    ax4.set_title("AUROC"); ax4.set_xlabel("Epoch"); ax4.set_ylabel("AUROC")



    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"📈 Saved curves to: {save_path}")
    if show:
        plt.show()
    return fig

def _save_pr_long_csv(val_metrics: dict, out_csv: str, class_names=("no_tumor","benign","malignant")):
    import numpy as np, pandas as pd
    rec = np.asarray(val_metrics.get("val_pr_macro_recall", []), dtype=float)
    pm  = np.asarray(val_metrics.get("val_pr_macro_precision", []), dtype=float)
    per_cls = val_metrics.get("val_pr_precision_per_class", None)

    if rec.size == 0 or pm.size == 0:
        print("[warn] No PR arrays present; skipping long CSV.")
        return

    rows = [{"recall": r, "curve": "macro", "class": "macro", "precision": p}
            for r, p in zip(rec, pm)]

    if isinstance(per_cls, (list, tuple)) and len(per_cls) > 0:
        for ci, pvec in enumerate(per_cls):
            cname = class_names[ci] if ci < len(class_names) else f"class_{ci}"
            pvec = np.asarray(pvec, dtype=float)
            # ensure same length as recall grid
            n = min(len(rec), len(pvec))
            rows.extend({"recall": float(rec[j]), "curve": "per_class", "class": cname, "precision": float(pvec[j])}
                        for j in range(n))

    pd.DataFrame(rows).to_csv(out_csv, index=False)


# Map: model name -> weights enum (to get mean/std/size)
def get_weights_enum(model_name, pretrained=True):
    if not pretrained:
        return None
    mapping = {
        "ResNet152": models.ResNet152_Weights.DEFAULT,
        "efficientnet_v2_M": models.EfficientNet_V2_M_Weights.IMAGENET1K_V1,
        "efficientnet_v2_L": models.EfficientNet_V2_L_Weights.IMAGENET1K_V1,
        "efficientnet_b5": models.EfficientNet_B5_Weights.DEFAULT,
        "efficientnet_b6": models.EfficientNet_B6_Weights.DEFAULT,
        "efficientnet_b7": models.EfficientNet_B7_Weights.DEFAULT,
        "ConvNeXt_Large": models.ConvNeXt_Large_Weights.DEFAULT,
        "Swin_V2_B": models.Swin_V2_B_Weights.IMAGENET1K_V1,
        "MaxVit_T": models.MaxVit_T_Weights.IMAGENET1K_V1,
        "MobileNet_V3_Large": models.MobileNet_V3_Large_Weights.DEFAULT,
    }
    return mapping.get(model_name, None)


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def _current_lr(optimizer):
    for pg in optimizer.param_groups:
        return pg.get("lr", None)

# --- Effective-Number (EN) class weights (tiny helper) ---
def compute_en_weights(counts, beta=0.995, normalize=True):
    counts = np.asarray(counts, dtype=np.float64)
    eff = (1.0 - np.power(beta, counts)) / (1.0 - beta)
    eff[eff == 0.0] = 1e-12  # avoid div/0 for empty classes
    w = 1.0 / eff
    if normalize:
        s = np.sum(w)
        w = w * (len(w) / s) if s > 0 else w
    return torch.tensor(w, dtype=torch.float32)

def make_en_weighted_ce(train_labels, beta=0.995, normalize=True, device="cpu"):
    counts = np.bincount(np.asarray(train_labels, dtype=int), minlength=len(LABEL_MAP))
    return nn.CrossEntropyLoss(weight=compute_en_weights(counts, beta, normalize).to(device))

# --- Save CM (counts + row-normalized) ---
def _save_cm_both(cm_counts, out_counts, out_rownorm, class_names=("no_tumor","benign","malignant")):
    cm = np.array(cm_counts, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.where(row_sums == 0, 1, row_sums))
    # with headers
    cols = list(class_names)
    pd.DataFrame(cm_counts, columns=cols).to_csv(out_counts, index=False)
    pd.DataFrame(cm_norm,   columns=cols).to_csv(out_rownorm, index=False)

# --- Save per-image predictions (CSV/Parquet) ---
def _save_predictions_table(preds, out_path, meta):
    df = pd.DataFrame({
        "image_id": preds["image_ids"],
        "y_true": preds["labels"],
        "y_pred": preds["preds"],
        "p_no_tumor": preds["probs"][:, 0],
        "p_benign": preds["probs"][:, 1],
        "p_malignant": preds["probs"][:, 2],
    })
    if "tumor_names" in preds and len(preds["tumor_names"]) == len(df):
        df["tumor_name"] = preds["tumor_names"]         
    df["correct"] = (df["y_true"] == df["y_pred"]).astype(int)
    for k, v in (meta or {}).items():
        df[k] = v
    if out_path.endswith(".parquet"):
        try:
            df.to_parquet(out_path, index=False)
            return
        except Exception:
            out_path = out_path.replace(".parquet", ".csv")
    df.to_csv(out_path, index=False)

# --- Calibration split helper (10% of dev_all) ---
def make_calibration_split(
    dev_all_df: pd.DataFrame,
    *,
    frac: float = 0.10,
    label_col: str = "label_int",
    group_col: str | None = None,  
    seed: int = 42,
    save_dir: str | None = None
):
    """
    Creates a calibration subset from dev_all (train∪val), stratified by label.
    If group_col is provided, does per-class group-aware sampling (no patient leakage).
    Writes calibration_ids.csv + calibration_meta.json under SAVE_DIR/_full_dev/calibration.
    Returns (cal_df, dev_train_df).
    """
    dev_all_df = dev_all_df.copy()
    assert label_col in dev_all_df.columns, f"'{label_col}' not in dev_all_df columns: {dev_all_df.columns.tolist()}"

    rng = np.random.RandomState(seed)

    if group_col is None:
        # simple stratified sampling by labels
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
        idx_cal, _ = next(sss.split(dev_all_df, dev_all_df[label_col]))
        cal_idx = dev_all_df.iloc[idx_cal].index
    else:
        # per-class group-aware sampling to preserve class proportions
        from sklearn.model_selection import GroupShuffleSplit
        cal_indices = []
        for cls in sorted(dev_all_df[label_col].unique()):
            sub = dev_all_df[dev_all_df[label_col] == cls]
            gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
            i_cal, _ = next(gss.split(sub, groups=sub[group_col]))
            cal_indices.extend(sub.iloc[i_cal].index.tolist())
        cal_idx = pd.Index(sorted(cal_indices))

    cal_df     = dev_all_df.loc[cal_idx].copy()
    dev_train  = dev_all_df.drop(index=cal_idx).copy()

    # optional: write artifacts
    if save_dir is not None:
        cal_dir = os.path.join(save_dir, "_full_dev", "calibration")
        os.makedirs(cal_dir, exist_ok=True)
        # ids
        cal_df[["image_id", label_col]].to_csv(os.path.join(cal_dir, "calibration_ids.csv"), index=False)
        # meta
        meta = {
            "seed": seed,
            "frac": float(frac),
            "n_dev_all": int(dev_all_df.shape[0]),
            "n_calibration": int(cal_df.shape[0]),
            "n_train_after_split": int(dev_train.shape[0]),
            "label_col": label_col,
            "group_col": group_col,
            "class_counts_dev_all": dev_all_df[label_col].value_counts().sort_index().to_dict(),
            "class_counts_calibration": cal_df[label_col].value_counts().sort_index().to_dict(),
            "class_counts_train_after": dev_train[label_col].value_counts().sort_index().to_dict(),
        }
        with open(os.path.join(cal_dir, "calibration_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        # print a quick summary
        print("\n[Calibration split]")
        print("  dev_all class counts:", meta["class_counts_dev_all"])
        print("  calib   class counts:", meta["class_counts_calibration"])
        print("  train   class counts:", meta["class_counts_train_after"])

    return cal_df, dev_train

# --- Save macro AUPRC (and optional per-class PR) to CSV ---
def _save_pr_macro_csv(val_metrics: dict, out_csv: str, include_per_class: bool = True):
    """
    Expects the following keys in val_metrics:
      - 'val_pr_macro_recall' (list of floats, 0..1)
      - 'val_pr_macro_precision' (list of floats)
      - optionally 'val_pr_precision_per_class' (list of lists, same recall grid)
    """
    rec = val_metrics.get("val_pr_macro_recall")
    prec_m = val_metrics.get("val_pr_macro_precision")
    if rec is None or prec_m is None:
        return
    data = {"recall": rec, "precision_macro": prec_m}
    if include_per_class:
        per_cls = val_metrics.get("val_pr_precision_per_class")
        if isinstance(per_cls, (list, tuple)) and len(per_cls) > 0:
            for i, pc in enumerate(per_cls):
                data[f"precision_c{i}"] = pc
    pd.DataFrame(data).to_csv(out_csv, index=False)


def train_model(
    model_name: str,
    num_classes: int,
    save_dir: str,
    *,
    train_loader=None,
    val_loader=None,
    train_split_xlsx=None,
    val_split_xlsx=None,
    images_folder=None,
    annotations_folder=None,
    build_loaders_if_missing: bool = True,
    batch_size: int = 16,
    num_workers: int = 4,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    use_clahe: bool = False,
    image_size_override: int = None,
    epochs: int = 20,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    pretrained: bool = True,
    device: str = None,
    early_stop: bool = True,
    es_patience: int = 10,
    es_min_delta: float = 0.0,
    restore_best: bool = True,
    print_norm_info: bool = True,
    seeds: list[int] | None = None,
    restore_best_by: str = "acc",   # choose which best to restore ("acc" | "f1")
    monitor_metric: str = "acc",    # ("acc" or "macro_f1")
    fold_id: int | None = None, 
    criterion_override: nn.Module | None = None,
    ):

    """
    Trains a model. If `seeds` is provided, runs once per seed and saves each run
    under <save_dir>/<model_safe_name>/seed<SEED>/...
    If `seeds` is None, behavior matches the original single-run function.
    """
    import re, sys, platform, json
    from datetime import datetime
    from copy import deepcopy

    # ----- device / scaler
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ----- model transforms / norm info (unchanged)
    weights_enum = get_weights_enum(model_name, pretrained=pretrained)
    norm_info = {}
    if weights_enum is not None:
        tfms = weights_enum.transforms()
        crop_size = tfms.crop_size
        default_img_size = int(crop_size[0] if isinstance(crop_size, (list, tuple)) else crop_size)
        mean = [float(m) for m in tfms.mean]
        std  = [float(s) for s in tfms.std]
        img_size = int(image_size_override) if image_size_override is not None else default_img_size
        norm_info = {"mean": mean, "std": std, "image_size": img_size}
        if print_norm_info:
            print(f"\n--- Using weights transforms for {model_name} ---")
            print(" Mean:", mean)
            print(" Std:", std)
            print(" Image size:", img_size, "(override applied)" if image_size_override else "")
            print()
    else:
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]
        img_size = image_size_override if image_size_override is not None else 224
        norm_info = {"mean": mean, "std": std, "image_size": img_size}

    # ----- base model folder (unchanged), seed subfolders handled later
    ##########################################################################################

    # Is this correct ? 
    _ensure_dir(save_dir)
    safe_name = re.sub(r'[^a-zA-Z0-9_\-]+', '_', str(model_name)).lower()

    # add img size and clahe levels; optional fold level
    base_model_dir = os.path.join(
        save_dir,
        safe_name,
        f"img{int(norm_info.get('image_size', 0))}",
        f"clahe_{int(bool(use_clahe))}",
    )
    if fold_id is not None:
        base_model_dir = os.path.join(base_model_dir, f"fold{int(fold_id)}")
    _ensure_dir(base_model_dir)
    #################################################################################################
    # ----- helpers for seeding and workers
    def _seed_everything(seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            # Albumentations global seed (if available)
            A.set_seed(seed)  # type: ignore[attr-defined]
        except Exception:
            pass

    def _make_worker_init_fn(base_seed: int):
        def _init_fn(worker_id: int):
            s = base_seed + worker_id
            random.seed(s)
            np.random.seed(s)
            torch.manual_seed(s)
            try:
                A.set_seed(s)  # type: ignore[attr-defined]
            except Exception:
                pass
        return _init_fn

    # if no multi-seed list provided, run once like before
    seeds_to_run = list(seeds) if seeds is not None else [None]

    last_result = None  # we will return the last seed's outputs to preserve signature

    # =========================
    # Loop over seeds (or once)
    # =========================
    for si, seed in enumerate(seeds_to_run):

        # 1) per-seed folder
        if seed is None:
            model_dir = base_model_dir
        else:
            model_dir = os.path.join(base_model_dir, f"seed{seed}")
            _ensure_dir(model_dir)

        # 2) seeding
        if seed is not None:
            _seed_everything(seed)

        # 3) (re)build model / optimizer / scheduler fresh per seed
        model = get_model(model_name, num_classes=num_classes, pretrained=pretrained).to(device)
        criterion = criterion_override if (criterion_override is not None) else nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=5,      
            cooldown=2,
            min_lr=1e-8,     
        )


        scaler = torch.amp.GradScaler(enabled=torch.cuda.is_available())

        # 4) (re)build loaders if needed so we can plug in a seeded generator
        tl, vl = train_loader, val_loader
        if tl is None or vl is None:
            if not build_loaders_if_missing:
                raise ValueError("No loaders provided and build_loaders_if_missing=False")

            required = [train_split_xlsx, val_split_xlsx, images_folder, annotations_folder]
            if any(x is None for x in required):
                raise ValueError("To auto-build loaders, provide train_split_xlsx, val_split_xlsx, images_folder, annotations_folder.")

            train_tfms = train_transformations(
                image_size=norm_info["image_size"],
                mean=tuple(norm_info["mean"]),
                std=tuple(norm_info["std"]),
                use_clahe=use_clahe
            )
            val_tfms = test_transformations(
                image_size=norm_info["image_size"],
                mean=tuple(norm_info["mean"]),
                std=tuple(norm_info["std"]),
                use_clahe=use_clahe
            )

            train_ds = BoneTumorDataset(
                train_split_xlsx, images_folder, annotations_folder,
                transform=train_tfms, return_tumor_name=True
            )
            val_ds = BoneTumorDataset(
                val_split_xlsx, images_folder, annotations_folder,
                transform=val_tfms, return_tumor_name=True
            )

            # seeded generator for shuffling
            gen = torch.Generator(device='cpu')
            if seed is not None:
                gen = gen.manual_seed(seed)

            worker_init = _make_worker_init_fn(seed if seed is not None else 0)

            tl = torch.utils.data.DataLoader(
                train_ds, batch_size=batch_size, shuffle=True,
                num_workers=num_workers, pin_memory=(pin_memory and torch.cuda.is_available()),
                persistent_workers=persistent_workers,
                generator=gen, worker_init_fn=worker_init
            )
            vl = torch.utils.data.DataLoader(
                val_ds, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, pin_memory=(pin_memory and torch.cuda.is_available()),
                persistent_workers=persistent_workers,
                worker_init_fn=worker_init
            )

        # 5) per-seed paths and history
        run_tag       = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(model_dir, f"run_{run_tag}")
        _ensure_dir(run_dir)
        best_f1_path  = os.path.join(run_dir, f"{safe_name}_best_f1.pt")
        best_acc_path = os.path.join(run_dir, f"{safe_name}_best_acc.pt")
        last_path     = os.path.join(run_dir, f"{safe_name}_last.pt")
        history_path  = os.path.join(run_dir, f"{safe_name}_history.json")


        best_f1_for_ckpt = -float("inf")
        best_acc_for_ckpt= -float("inf")
        best_acc_for_es  = -float("inf")
        best_state_f1 = deepcopy(model.state_dict())
        best_state_acc= deepcopy(model.state_dict())
        epochs_no_improve = 0
        best_acc_snapshot = None

        history = {
            "epoch": [], "train_loss": [], "train_acc": [], "train_macro_f1": [],
            "val_loss": [], "val_acc": [], "val_macro_f1": [], "val_auroc": [], "lr": [],
            "norm_info": norm_info
        }

        loss_name = "ce_en" if isinstance(criterion, nn.CrossEntropyLoss) and getattr(criterion, "weight", None) is not None else "ce"

        # --- NEW: run metadata for reproducibility ---
        history["meta"] = {
            "seed": seed,
            "clahe_enabled": bool(use_clahe),
            "scheduler_metric": monitor_metric,
            "early_stop_metric": monitor_metric,
            "loss_name": loss_name,
            "model_name": model_name,
            "image_size": int(norm_info.get("image_size", 0)),
            "optimizer": "AdamW",
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "epochs": int(epochs),
            "restore_best_by": restore_best_by,
            "env": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__ if "pd" in globals() else None,
            },
        }
        ######################################################################################
        history["meta"]["run_tag"] = run_tag
        history["meta"]["fold_id"] = -1 if (fold_id is None) else int(fold_id)

        #####################################################################################################
        def _fmt_list(xs, prec=3, max_items=20):
            xs = list(xs)
            if len(xs) > max_items:
                head = ", ".join(f"{v:.{prec}f}" for v in xs[:max_items])
                return f"[{head}, ...] (n={len(xs)})"
            return "[" + ", ".join(f"{v:.{prec}f}" for v in xs) + "]"

        def _save_perclass_report(tag, epoch, val_metrics):
            """
            Writes per-class Precision/Recall/Accuracy with Wilson 95% CIs.
            - Precision_i = TP_i / (TP_i + FP_i)
            - Recall_i    = TP_i / (TP_i + FN_i)
            - Accuracy_i  = (TP_i + TN_i) / N   (one-vs-rest)
            """
            import numpy as np
            from statsmodels.stats.proportion import proportion_confint

            class_names = ["Normal", "B-tumor", "M-tumor"]
            prec = val_metrics["val_precision_per_class"]
            rec  = val_metrics["val_recall_per_class"]
            f1_per = val_metrics.get("val_f1_per_class")
            cm   = np.array(val_metrics["val_confusion_matrix"], dtype=int)
            N    = int(cm.sum())

            rows = []
            for i in range(num_classes):
                cname = class_names[i] if i < len(class_names) else str(i)

                TP = int(cm[i, i])
                FN = int(cm[i, :].sum() - TP)
                FP = int(cm[:, i].sum() - TP)
                TN = N - TP - FP - FN

                # Wilson 95% for recall = TP / (TP+FN) when support > 0
                support = TP + FN
                if support > 0:
                    r_lo, r_hi = proportion_confint(TP, support, method="wilson")
                else:
                    r_lo = r_hi = float("nan")

                # Wilson 95% for precision = TP / (TP+FP) when pred_pos > 0
                pred_pos = TP + FP
                if pred_pos > 0:
                    p_lo, p_hi = proportion_confint(TP, pred_pos, method="wilson")
                else:
                    p_lo = p_hi = float("nan")

                # Wilson 95% for one-vs-rest accuracy = (TP+TN) / N
                a_lo, a_hi = proportion_confint(TP + TN, N, method="wilson")

                rows.append({
                    "Model":          model_name,
                    "Class":          cname,

                    "Precision":      float(prec[i]),
                    "Precision_low":  float(p_lo),
                    "Precision_high": float(p_hi),

                    "Recall":         float(rec[i]),
                    "Recall_low":     float(r_lo),
                    "Recall_high":    float(r_hi),

                    "F1":             float(f1_per[i]) if f1_per is not None else float("nan"),

                    "Accuracy":       float((TP + TN) / N),
                    "Accuracy_low":   float(a_lo),
                    "Accuracy_high":  float(a_hi),

                    # optional auditing fields
                    "TP": TP, "FN": FN, "FP": FP, "TN": TN, "Support": support, "PredictedPos": pred_pos,
                })

            out_csv = os.path.join(run_dir, f"{safe_name}_perclass_{tag}_epoch{epoch}.csv")
            pd.DataFrame(rows).to_csv(out_csv, index=False)


        # 6) train loop
        # keep latest val predictions/CM so we can save "last" once ---
        last_predictions_val = None
        cm_counts_last = None

        for epoch in range(1, epochs + 1):
            print(f"\n===== Epoch {epoch}/{epochs} — {model_name} "
                  f"{'(seed='+str(seed)+')' if seed is not None else ''} =====")

            train_loss, train_acc, train_f1 = train_one_epoch(
                model, tl, criterion, optimizer, device, scaler
            )
            val_metrics, predictions_val = validate_model(
                model, vl, criterion, device, num_classes=num_classes
            )
            last_predictions_val = predictions_val  # keep the latest

            # decide which validation metric to monitor
            if monitor_metric == "acc":
                monitored_value = float(val_metrics["val_acc"])
            elif monitor_metric == "macro_f1":
                monitored_value = float(val_metrics["val_macro_f1"])
            else:
                raise ValueError("monitor_metric must be 'acc' or 'macro_f1'")

            cm_counts = np.array(val_metrics["val_confusion_matrix"], dtype=int)
            cm_counts_last = cm_counts  # track the most recent counts


            prev_lr = _current_lr(optimizer)
            scheduler.step(monitored_value)
            new_lr = _current_lr(optimizer)

            if new_lr is not None and prev_lr is not None and new_lr < prev_lr:
                print(f"🔻 ReduceLROnPlateau: LR reduced {prev_lr:.3e} → {new_lr:.3e}")
                epochs_no_improve = 0            # reset ES window after LR drop

            curr_lr = new_lr if new_lr is not None else prev_lr


            print(
                f"Train: loss={train_loss:.4f} acc={train_acc:.4f} f1={train_f1:.4f} | "
                f"Val: loss={val_metrics['val_loss']:.4f} acc={val_metrics['val_acc']:.4f} "
                f"f1={val_metrics['val_macro_f1']:.4f} auroc={val_metrics['val_auroc'] if val_metrics['val_auroc'] is not None else 'n/a'} | "
                f"lr={curr_lr}"
            )

            history["epoch"].append(epoch)
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["train_macro_f1"].append(train_f1)
            history["val_loss"].append(val_metrics["val_loss"])
            history["val_acc"].append(val_metrics["val_acc"])
            history["val_macro_f1"].append(val_metrics["val_macro_f1"])
            history["val_auroc"].append(val_metrics["val_auroc"])
            history["lr"].append(curr_lr)

            per_class_acc = val_metrics.get("val_acc_per_class") or val_metrics.get("val_recall_per_class")
            overall_p_micro = val_metrics.get("val_precision_micro", val_metrics["val_acc"])
            overall_r_micro = val_metrics.get("val_recall_micro",  val_metrics["val_acc"])

            # ----- Save BEST checkpoint by F1 -----
            improved_f1 = val_metrics["val_macro_f1"] > (best_f1_for_ckpt + es_min_delta)
            if improved_f1:
                best_f1_for_ckpt = val_metrics["val_macro_f1"]
                best_state_f1 = deepcopy(model.state_dict())
                torch.save(
                    {
                        "model_state_dict": best_state_f1,
                        "model_name": model_name,
                        "num_classes": num_classes,
                        "pretrained": pretrained,
                        "loss_name": loss_name,
                        "norm_info": norm_info,
                        "epoch": epoch,
                        "val_loss": val_metrics["val_loss"],
                        "val_acc": val_metrics["val_acc"],
                        "val_macro_f1": val_metrics["val_macro_f1"],
                        "val_auroc": val_metrics["val_auroc"],
                        "val_precision_macro": val_metrics["val_precision_macro"],
                        "val_recall_macro": val_metrics["val_recall_macro"],
                        "val_precision_weighted": val_metrics["val_precision_weighted"],
                        "val_recall_weighted": val_metrics["val_recall_weighted"],
                        "val_precision_micro": float(overall_p_micro),
                        "val_recall_micro": float(overall_r_micro),
                        "val_precision_per_class": val_metrics["val_precision_per_class"],
                        "val_recall_per_class": val_metrics["val_recall_per_class"],
                        "val_acc_per_class": per_class_acc,
                        "val_support_per_class": val_metrics["val_support_per_class"],
                        "val_f1_per_class": list(val_metrics["val_f1_per_class"]),
                        "seed": seed,
                        "clahe_enabled": bool(use_clahe),
                        "scheduler_metric": monitor_metric,
                        "early_stop_metric": monitor_metric,
                        "optimizer": "AdamW",
                        "lr": float(lr),
                        "weight_decay": float(weight_decay),
                        "epochs": int(epochs),
                        "restore_best_by": restore_best_by,
                    },
                    best_f1_path,
                )
                np.savetxt(
                    os.path.join(run_dir, f"{safe_name}_val_cm_best_f1_epoch{epoch}.csv"),
                    cm_counts, fmt="%d", delimiter=","
                )
                _save_perclass_report("best_f1", epoch, val_metrics)
                _save_pr_long_csv(val_metrics, os.path.join(run_dir, f"{safe_name}_dev_macro_pr_points_best_f1.csv"),
                  class_names=["no_tumor","benign","malignant"])


                ##########################################################################
                # Is this in the right place ? 

                # Row-normalized CM
                _save_cm_both(
                    cm_counts,
                    os.path.join(run_dir, f"{safe_name}_cm_best_f1_counts.csv"),
                    os.path.join(run_dir, f"{safe_name}_cm_best_f1_rownorm.csv"),
                )

                # Per-image predictions
                _save_predictions_table(
                    predictions_val,
                    os.path.join(run_dir, f"{safe_name}_preds_val_best_f1.csv"),
                    dict(model_name=model_name, fold_id=history["meta"]["fold_id"], seed=(-1 if seed is None else seed),
                        clahe=int(use_clahe), epoch=epoch, run_tag=run_tag)
                )

                # Small JSON snapshot next to checkpoint
                best_f1_json = {
                    "val_loss": float(val_metrics["val_loss"]),
                    "val_acc": float(val_metrics["val_acc"]),
                    "val_macro_f1": float(val_metrics["val_macro_f1"]),
                    "val_auroc": (None if val_metrics["val_auroc"] is None else float(val_metrics["val_auroc"])),
                    "val_precision_macro": float(val_metrics["val_precision_macro"]),
                    "val_recall_macro": float(val_metrics["val_recall_macro"]),
                    "val_precision_weighted": float(val_metrics["val_precision_weighted"]),
                    "val_recall_weighted": float(val_metrics["val_recall_weighted"]),
                    "val_precision_micro": float(overall_p_micro),
                    "val_recall_micro": float(overall_r_micro),
                    "val_precision_per_class": list(val_metrics["val_precision_per_class"]),
                    "val_recall_per_class": list(val_metrics["val_recall_per_class"]),
                    "val_acc_per_class": list(per_class_acc),
                    "val_support_per_class": list(val_metrics["val_support_per_class"]),
                    "val_f1_per_class": list(val_metrics["val_f1_per_class"]),
                    "val_ap_macro": float(val_metrics["val_ap_macro"]),
                    "val_ap_per_class": list(val_metrics["val_ap_per_class"])
                }
                history["best_f1_metrics"] = best_f1_json
                with open(os.path.join(run_dir, f"{safe_name}_metrics_best_f1.json"), "w") as f:
                    json.dump(best_f1_json, f, indent=2)

                # PR curve CSV (dev/calibration) at BEST F1
                _save_pr_macro_csv(
                    val_metrics,
                    os.path.join(run_dir, f"{safe_name}_dev_macro_auprc_curve_best_f1.csv"),
                    include_per_class=True
)

                #############################################################################3333

                print("Saved BEST (by F1). "
                      f"Per-class acc: {_fmt_list(per_class_acc)} | "
                      f"Overall P (micro/macro/weighted): "
                      f"{overall_p_micro:.3f}/{val_metrics['val_precision_macro']:.3f}/{val_metrics['val_precision_weighted']:.3f} | "
                      f"Overall R (micro/macro/weighted): "
                      f"{overall_r_micro:.3f}/{val_metrics['val_recall_macro']:.3f}/{val_metrics['val_recall_weighted']:.3f}")

            # ----- Save BEST checkpoint by ACCURACY -----
            if val_metrics["val_acc"] > (best_acc_for_ckpt + es_min_delta):
                best_acc_for_ckpt = val_metrics["val_acc"]
                best_state_acc = deepcopy(model.state_dict())
                torch.save(
                    {
                        "model_state_dict": best_state_acc,
                        "model_name": model_name,
                        "num_classes": num_classes,
                        "pretrained": pretrained,
                        "loss_name": loss_name,
                        "norm_info": norm_info,
                        "epoch": epoch,
                        "val_loss": val_metrics["val_loss"],
                        "val_acc": val_metrics["val_acc"],
                        "val_macro_f1": val_metrics["val_macro_f1"],
                        "val_auroc": val_metrics["val_auroc"],
                        "val_precision_macro": val_metrics["val_precision_macro"],
                        "val_recall_macro": val_metrics["val_recall_macro"],
                        "val_precision_weighted": val_metrics["val_precision_weighted"],
                        "val_recall_weighted": val_metrics["val_recall_weighted"],
                        "val_precision_micro": float(overall_p_micro),
                        "val_recall_micro": float(overall_r_micro),
                        "val_precision_per_class": val_metrics["val_precision_per_class"],
                        "val_recall_per_class": val_metrics["val_recall_per_class"],
                        "val_acc_per_class": per_class_acc,
                        "val_support_per_class": val_metrics["val_support_per_class"],
                        "val_f1_per_class": val_metrics["val_f1_per_class"],
                        "seed": seed,
                        "clahe_enabled": bool(use_clahe),
                        "scheduler_metric": monitor_metric,
                        "early_stop_metric": monitor_metric,
                        "optimizer": "AdamW",
                        "lr": float(lr),
                        "weight_decay": float(weight_decay),
                        "epochs": int(epochs),
                        "restore_best_by": restore_best_by,

                    },
                    best_acc_path,
                )
                np.savetxt(
                    os.path.join(run_dir, f"{safe_name}_val_cm_best_acc_epoch{epoch}.csv"),
                    cm_counts, fmt="%d", delimiter=","
                )
                _save_perclass_report("best_acc", epoch, val_metrics)
                _save_pr_long_csv(val_metrics, os.path.join(run_dir, f"{safe_name}_dev_macro_pr_points_best_acc.csv"),
                  class_names=["no_tumor","benign","malignant"])

                _save_cm_both(
                    cm_counts,
                    os.path.join(run_dir, f"{safe_name}_cm_best_acc_counts.csv"),
                    os.path.join(run_dir, f"{safe_name}_cm_best_acc_rownorm.csv"),
                )
                _save_predictions_table(
                    predictions_val,
                    os.path.join(run_dir, f"{safe_name}_preds_val_best_acc.csv"),
                    dict(model_name=model_name, fold_id=history["meta"]["fold_id"], seed=(-1 if seed is None else seed),
                        clahe=int(use_clahe), epoch=epoch, run_tag=run_tag)
                )

                history["best_acc_metrics"] = {
                    "val_loss": float(val_metrics["val_loss"]),
                    "val_acc": float(val_metrics["val_acc"]),
                    "val_macro_f1": float(val_metrics["val_macro_f1"]),
                    "val_auroc": None if val_metrics["val_auroc"] is None else float(val_metrics["val_auroc"]),
                    "val_precision_macro": float(val_metrics["val_precision_macro"]),
                    "val_recall_macro": float(val_metrics["val_recall_macro"]),
                    "val_precision_weighted": float(val_metrics["val_precision_weighted"]),
                    "val_recall_weighted": float(val_metrics["val_recall_weighted"]),
                    "val_precision_micro": float(overall_p_micro),
                    "val_recall_micro": float(overall_r_micro),
                    "val_precision_per_class": list(val_metrics["val_precision_per_class"]),
                    "val_recall_per_class": list(val_metrics["val_recall_per_class"]),
                    "val_acc_per_class": list(per_class_acc),
                    "val_support_per_class": list(val_metrics["val_support_per_class"]),
                    "val_f1_per_class":        list(val_metrics["val_f1_per_class"]),
                }

                history["best_acc_metrics"]["val_ap_macro"] = float(val_metrics["val_ap_macro"])
                history["best_acc_metrics"]["val_ap_per_class"] = list(val_metrics["val_ap_per_class"])

                with open(os.path.join(run_dir, f"{safe_name}_metrics_best_acc.json"), "w") as f:
                    json.dump(history["best_acc_metrics"], f, indent=2)

                _save_pr_macro_csv(
                    val_metrics,
                    os.path.join(run_dir, f"{safe_name}_dev_macro_auprc_curve_best_acc.csv"),
                    include_per_class=True
                )

                print("Saved BEST (by ACC). "
                      f"Per-class acc: {_fmt_list(per_class_acc)} | "
                      f"Overall P (micro/macro/weighted): "
                      f"{overall_p_micro:.3f}/{val_metrics['val_precision_macro']:.3f}/{val_metrics['val_precision_weighted']:.3f} | "
                      f"Overall R (micro/macro/weighted): "
                      f"{overall_r_micro:.3f}/{val_metrics['val_recall_macro']:.3f}/{val_metrics['val_recall_weighted']:.3f}")

            # ----- Early stopping on monitored metric ("acc" or "macro_f1") -----
            improved_for_es = monitored_value > (best_acc_for_es + es_min_delta)
            if improved_for_es:
                best_acc_for_es = monitored_value
                epochs_no_improve = 0

                # keep the detailed snapshot only when we monitor accuracy
                if monitor_metric == "acc":
                    best_acc_snapshot = {
                        "epoch": epoch,
                        "val_acc": float(val_metrics["val_acc"]),
                        "p_micro": float(overall_p_micro),
                        "r_micro": float(overall_r_micro),
                        "p_macro": float(val_metrics["val_precision_macro"]),
                        "r_macro": float(val_metrics["val_recall_macro"]),
                        "p_weighted": float(val_metrics["val_precision_weighted"]),
                        "r_weighted": float(val_metrics["val_recall_weighted"]),
                        "per_class_acc": list(per_class_acc),
                    }
            else:
                epochs_no_improve += 1

            # always save last
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": model_name,
                    "num_classes": num_classes,
                    "pretrained": pretrained,
                    "loss_name": loss_name,
                    "norm_info": norm_info,
                    "epoch": epoch,
                    "val_loss": val_metrics["val_loss"],
                    "val_acc": val_metrics["val_acc"],
                    "val_macro_f1": val_metrics["val_macro_f1"],
                    "val_auroc": val_metrics["val_auroc"],
                    "val_precision_macro": val_metrics["val_precision_macro"],
                    "val_recall_macro": val_metrics["val_recall_macro"],
                    "val_precision_weighted": val_metrics["val_precision_weighted"],
                    "val_recall_weighted": val_metrics["val_recall_weighted"],
                    "val_precision_micro": float(overall_p_micro),
                    "val_recall_micro": float(overall_r_micro),
                    "val_precision_per_class": val_metrics["val_precision_per_class"],
                    "val_recall_per_class": val_metrics["val_recall_per_class"],
                    "val_acc_per_class": per_class_acc,
                    "val_support_per_class": val_metrics["val_support_per_class"],
                    "val_f1_per_class":        val_metrics["val_f1_per_class"],
                    "seed": seed,
                    "clahe_enabled": bool(use_clahe),
                    "scheduler_metric": monitor_metric,
                    "early_stop_metric": monitor_metric,
                    "optimizer": "AdamW",
                    "lr": float(lr),
                    "weight_decay": float(weight_decay),
                    "epochs": int(epochs),
                    "restore_best_by": restore_best_by,
                },
                last_path,
            )
            np.savetxt(
                os.path.join(run_dir, f"{safe_name}_val_cm_last_epoch{epoch}.csv"),
                cm_counts, fmt="%d", delimiter=","
            )
            _save_perclass_report("last", epoch, val_metrics)
            _save_pr_long_csv(val_metrics, os.path.join(run_dir, f"{safe_name}_dev_macro_pr_points_last.csv"),
                  class_names=["no_tumor","benign","malignant"])


            # PR curve CSV (dev/calibration) at LAST
            _save_pr_macro_csv(
                val_metrics,
                os.path.join(run_dir, f"{safe_name}_dev_macro_auprc_curve_last.csv"),
                include_per_class=True
            )

            #############################################################################################
            try:
                with open(history_path, "w") as f:
                    json.dump(history, f, indent=2)
            except Exception as e:
                print(f"Warning: failed to write history JSON: {e}")
            ##################################################################################################

            if early_stop and epochs_no_improve >= es_patience:
                print(f"Early stopping triggered (no {monitor_metric.upper()} improvement ≥ {es_min_delta} for {es_patience} epochs).")
                break

        ##########################################################################
        # Is this in the right place ? 

        # Save row-norm CM + preds + metrics for 'last' once per run
        # --- Save "last" extras once per run ---
        try:
            if cm_counts_last is not None:
                _save_cm_both(
                    cm_counts_last,
                    os.path.join(run_dir, f"{safe_name}_cm_last_counts.csv"),
                    os.path.join(run_dir, f"{safe_name}_cm_last_rownorm.csv"),
                )
            if last_predictions_val is not None:
                _save_predictions_table(
                    last_predictions_val,
                    os.path.join(run_dir, f"{safe_name}_preds_val_last.csv"),
                    dict(model_name=model_name,
                        fold_id=history["meta"].get("fold_id", -1),
                        seed=(-1 if seed is None else seed),
                        clahe=int(use_clahe),
                        epoch=(history["epoch"][-1] if history["epoch"] else -1),
                        run_tag=run_tag)
                )
            last_json = {
                "val_loss": float(history["val_loss"][-1]) if history["val_loss"] else None,
                "val_acc": float(history["val_acc"][-1]) if history["val_acc"] else None,
                "val_macro_f1": float(history["val_macro_f1"][-1]) if history["val_macro_f1"] else None,
                "val_auroc": (None if (not history["val_auroc"] or history["val_auroc"][-1] is None)
                            else float(history["val_auroc"][-1])),
            }
            last_json["val_ap_macro"] = float(val_metrics.get("val_ap_macro", float("nan")))
            last_json["val_ap_per_class"] = list(val_metrics.get("val_ap_per_class", []))

            if "val_f1_per_class" in val_metrics:
                last_json["val_f1_per_class"] = list(val_metrics["val_f1_per_class"])
            with open(os.path.join(run_dir, f"{safe_name}_metrics_last.json"), "w") as f:
                json.dump(last_json, f, indent=2)
        except Exception as _e:
            print(f"[warn] failed to save 'last' extras: {_e}")


        ############################################################################


        # restore best weights if requested (explicit by metric)
        if restore_best:
            if str(restore_best_by).lower() == "f1":
                model.load_state_dict(best_state_f1)
            else:
                model.load_state_dict(best_state_acc)


        curves_path = os.path.join(run_dir, f"{safe_name}_curves.png")
        try:
            plot_history(history, save_path=curves_path, show=True)
        except Exception as e:
            print(f"Warning: failed to plot training curves: {e}")

        if best_acc_snapshot is not None:
            print("\nBest-Accuracy Model Summary")
            print(f"  Epoch: {best_acc_snapshot['epoch']}")
            print(f"  Best Val Accuracy: {best_acc_snapshot['val_acc']:.4f}")
            print("  Overall Precision (micro/macro/weighted): "
                  f"{best_acc_snapshot['p_micro']:.4f}/"
                  f"{best_acc_snapshot['p_macro']:.4f}/"
                  f"{best_acc_snapshot['p_weighted']:.4f}")
            print("  Overall Recall    (micro/macro/weighted): "
                  f"{best_acc_snapshot['r_micro']:.4f}/"
                  f"{best_acc_snapshot['r_macro']:.4f}/"
                  f"{best_acc_snapshot['r_weighted']:.4f}")
            print(f"  Per-class accuracies: {_fmt_list(best_acc_snapshot['per_class_acc'], prec=4)}")

        # --- non-final seeds → free memory aggressively (OOM protection) ---
        if si < len(seeds_to_run) - 1:
            try:
                import matplotlib.pyplot as plt
                plt.close('all')
            except Exception:
                pass

            # (optional) shut down DataLoader workers before dropping references
            try:
                if 'tl' in locals() and hasattr(tl, '_iterator') and tl._iterator is not None:
                    tl._iterator._shutdown_workers()  # private API; best-effort
                if 'vl' in locals() and hasattr(vl, '_iterator') and vl._iterator is not None:
                    vl._iterator._shutdown_workers()
            except Exception:
                pass

            # Explicitly drop heavy local references
            for _cmd in (
                "del model", "del optimizer", "del scheduler", "del scaler", "del criterion",
                "del tl", "del vl", "del train_ds", "del val_ds",
                "del best_state_f1", "del best_state_acc", "del history", "del best_acc_snapshot",
                "del last_predictions_val", "del cm_counts_last",
            ):
                try:
                    exec(_cmd)
                except Exception:
                    pass

            import gc as _gc, torch as _torch
            try:
                _gc.collect()
                if _torch.cuda.is_available():
                    try: _torch.cuda.synchronize()
                    except Exception: pass
                    _torch.cuda.empty_cache()
                    _torch.cuda.ipc_collect()
            except Exception:
                pass
        
        else:
            # remember the last seed's result to preserve the original return type
            last_result = (model, history, {
                "best": best_f1_path,
                "best_acc": best_acc_path,
                "last": last_path,
                "history": history_path
            })

    # --- final cleanup after all seeds ---
    try:
        import matplotlib.pyplot as plt
        plt.close('all')
    except Exception:
        pass

    import gc as _gc, torch as _torch
    _gc.collect()
    if _torch.cuda.is_available():
        try: _torch.cuda.synchronize()
        except Exception: pass
        _torch.cuda.empty_cache()
        _torch.cuda.ipc_collect()

    # return exactly like before (last run), so existing code doesn't break
    return last_result



# --- Strict test evaluation helper (frozen weights) ---
def evaluate_split_with_ckpt(
    ckpt_path: str,
    split_df: pd.DataFrame,
    *,
    images_folder: str,
    annotations_folder: str,
    tag_prefix: str = "test_final",
    save_dir: str,
    use_clahe: bool | None = None,
    batch_size: int = 16,
    num_workers: int = 4,
    device: str | None = None,
):
    """
    Loads BEST_F1 (or any) checkpoint and evaluates on a provided split (e.g. 'test').
    Writes metrics JSON, preds, CM CSVs, and macro AUPRC curve CSV under:
      save_dir/_full_dev/test_eval/
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(save_dir, "_full_dev", "test_eval"), exist_ok=True)

    # load ckpt
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model_name  = ckpt["model_name"]
    num_classes = int(ckpt["num_classes"])
    norm_info   = ckpt.get("norm_info", {"mean":[0.485,0.456,0.406], "std":[0.229,0.224,0.225], "image_size":224})
    clahe_flag  = ckpt.get("clahe_enabled", False) if use_clahe is None else bool(use_clahe)

    mean = tuple(float(x) for x in norm_info["mean"])
    std  = tuple(float(x) for x in norm_info["std"])
    img_size = int(norm_info["image_size"])

    val_tfms = test_transformations(image_size=img_size, mean=mean, std=std, use_clahe=clahe_flag)

    test_ds = BoneTumorDataset(
        split_df["image_id"].tolist(), images_folder, annotations_folder,
        transform=val_tfms, return_tumor_name=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(), persistent_workers=True
    )

    model = get_model(model_name, num_classes=num_classes, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    criterion = nn.CrossEntropyLoss()

    # evaluate
    val_metrics, preds = validate_model(model, test_loader, criterion, device, num_classes=num_classes)

    # --- NEW: write per-class metrics table for TEST ---
    def _save_perclass_table_test(val_metrics, out_csv):
        import numpy as np, pandas as pd
        cm = np.array(val_metrics["val_confusion_matrix"], dtype=int)
        N = int(cm.sum())
        prec = val_metrics["val_precision_per_class"]
        rec  = val_metrics["val_recall_per_class"]
        f1   = val_metrics.get("val_f1_per_class")
        names = ["no_tumor","benign","malignant"]
        rows = []
        for i, cname in enumerate(names):
            TP = int(cm[i, i])
            FN = int(cm[i, :].sum() - TP)
            FP = int(cm[:, i].sum() - TP)
            TN = N - TP - FP - FN
            rows.append({
                "Class": cname,
                "Precision": float(prec[i]),
                "Recall": float(rec[i]),
                "F1": (float(f1[i]) if f1 is not None else float("nan")),
                "Accuracy_1vRest": float((TP + TN) / max(N, 1)),
                "Support": int(TP + FN),
                "TP": TP, "FP": FP, "FN": FN, "TN": TN,
            })
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    # write artifacts
    base = os.path.join(save_dir, "_full_dev", "test_eval")
    safe = re.sub(r'[^a-zA-Z0-9_\-]+', '_', str(model_name)).lower()
    # per-class CSV
    _save_perclass_table_test(val_metrics, os.path.join(base, f"{safe}_{tag_prefix}_perclass_metrics.csv"))
    # JSON metrics
    out_json = os.path.join(base, f"{safe}_{tag_prefix}_metrics.json")
    with open(out_json, "w") as f:
        json.dump({
            "test_acc": float(val_metrics["val_acc"]),
            "test_macro_f1": float(val_metrics["val_macro_f1"]),
            "test_auroc": (None if val_metrics["val_auroc"] is None else float(val_metrics["val_auroc"])),
            "test_ap_macro": float(val_metrics.get("val_ap_macro", float("nan"))),
            "test_ap_per_class": list(val_metrics.get("val_ap_per_class", [])),
            "test_precision_per_class": list(val_metrics.get("val_precision_per_class", [])),
            "test_recall_per_class": list(val_metrics.get("val_recall_per_class", [])),
            "test_support_per_class": list(val_metrics.get("val_support_per_class", [])),
        }, f, indent=2)

    # PR curve CSV
    _save_pr_macro_csv(
        {**val_metrics, "val_pr_macro_recall": val_metrics.get("val_pr_macro_recall"),
                       "val_pr_macro_precision": val_metrics.get("val_pr_macro_precision"),
                       "val_pr_precision_per_class": val_metrics.get("val_pr_precision_per_class")},
        os.path.join(base, f"{safe}_{tag_prefix}_macro_auprc_curve.csv"),
        include_per_class=True
    )

    _save_pr_long_csv(val_metrics, os.path.join(base, f"{safe}_{tag_prefix}_macro_pr_points.csv"),
                  class_names=["no_tumor","benign","malignant"])

    # Confusion matrices
    cm = np.array(val_metrics["val_confusion_matrix"], dtype=int)
    _save_cm_both(
        cm,
        os.path.join(base, f"{safe}_{tag_prefix}_cm_counts.csv"),
        os.path.join(base, f"{safe}_{tag_prefix}_cm_rownorm.csv"),
    )
    # Predictions table
    _save_predictions_table(
        preds,
        os.path.join(base, f"{safe}_{tag_prefix}_preds.csv"),
        dict(model_name=model_name, tag=tag_prefix)
    )
    print(f"[OK] Wrote test artifacts to: {base}")


######################################################################################333333333333
def aggregate_seeds_ci(
    save_dir: str,
    model_name: str,
    metrics=("val_acc", "val_macro_f1"),
    image_size_override: int | None = None,
    tag: str = "best_acc",   # ← NEW: "best_acc" | "best_f1" | "last"
):

    import re, json, os
    import pandas as pd
    import torch
    import numpy as np
    from statsmodels.stats.api import DescrStatsW

    safe = re.sub(r'[^a-zA-Z0-9_\-]+', '_', str(model_name)).lower()
    if image_size_override is not None:
        safe = f"{safe}_image_size{image_size_override}"

    model_root = os.path.join(save_dir, safe)
    if not os.path.isdir(model_root):
        print(f"[error] model folder not found: {model_root}")
        return

    seed_dirs = [d for d in os.listdir(model_root)
                 if d.startswith("seed") and os.path.isdir(os.path.join(model_root, d))]
    seed_dirs.sort(key=lambda x: (len(x), x))
    if not seed_dirs:
        seed_dirs = [""]

    rows = []
    for sd in seed_dirs:
        dpath = os.path.join(model_root, sd) if sd else model_root

        # descend into latest run_* if present
        run_dirs = [d for d in os.listdir(dpath)
                    if d.startswith("run_") and os.path.isdir(os.path.join(dpath, d))]
        run_dirs.sort()  # run_YYYYmmdd_HHMMSS sorts chronologically
        search_root = os.path.join(dpath, run_dirs[-1]) if run_dirs else dpath

        # Phase B writes "<safe>_metrics_<tag>.json" under run_*/
        json_path = os.path.join(search_root, f"{safe}_metrics_{tag}.json")
        ckpt_path = os.path.join(search_root,  f"{safe}_{tag}.pt")

        rec = {}
        if os.path.exists(json_path):
            with open(json_path, "r") as f:
                m = json.load(f)
            for k in metrics:
                if k in m:
                    rec[k] = float(m[k])
        elif os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu")
            for k in metrics:
                if k in ckpt:
                    rec[k] = float(ckpt[k])
        else:
            print(f"[warn] no metrics found in: {dpath}")
            continue

        if len(rec) < len(metrics):
            print(f"[warn] missing some requested metrics in: {dpath} ({list(rec.keys())})")
            continue

        seed_val = None
        if sd.startswith("seed"):
            try:
                seed_val = int(sd.replace("seed", ""))
            except Exception:
                seed_val = sd
        rows.append({"seed": (seed_val if seed_val is not None else 0), **rec})

    if not rows:
        print("No per-seed metrics found to aggregate.")
        return

    df = pd.DataFrame(rows).sort_values("seed")
    print("\nPer-seed metrics:")
    print(df.to_string(index=False))

    summary = []
    for k in metrics:
        vals = df[k].astype(float).values
        mean = float(np.mean(vals)) if len(vals) > 0 else float("nan")
        if len(vals) >= 2:
            ci_low, ci_high = DescrStatsW(vals, ddof=1).tconfint_mean(alpha=0.05)
            half = float((ci_high - ci_low) / 2.0)
        else:
            half = float("nan")
        summary.append({
            "model": model_name,
            "metric": k,
            "mean": mean,
            "ci95_halfwidth": half,
            "report": f"{mean:.4f} ± {half:.4f}"
        })

    out_csv = os.path.join(model_root, f"{safe}_{tag}_seed_agg_ci.csv")
    pd.DataFrame(summary).to_csv(out_csv, index=False)
    print(f"\nSaved CI summary to: {out_csv}")
    print(pd.DataFrame(summary)[["metric", "report"]].to_string(index=False))


def aggregate_perclass_seeds_ci(
    save_dir: str,
    model_name: str,
    tag: str = "best_acc",
    image_size_override: int | None = None,
    metrics=("Precision", "Recall", "Accuracy", "F1"),
):
    import re, glob, os
    import pandas as pd
    import numpy as np
    from statsmodels.stats.api import DescrStatsW

    safe = re.sub(r'[^a-zA-Z0-9_\-]+', '_', str(model_name)).lower()
    if image_size_override is not None:
        safe = f"{safe}_image_size{image_size_override}"

    model_root = os.path.join(save_dir, safe)
    if not os.path.isdir(model_root):
        print(f"[error] model folder not found: {model_root}")
        return

    seed_dirs = [d for d in os.listdir(model_root)
                 if d.startswith("seed") and os.path.isdir(os.path.join(model_root, d))]
    seed_dirs.sort(key=lambda x: (len(x), x))
    if not seed_dirs:
        seed_dirs = [""]

    per_seed_frames = []
    for sd in seed_dirs:
        dpath = os.path.join(model_root, sd) if sd else model_root

        # NEW: descend into latest run_* if present
        run_dirs = [d for d in os.listdir(dpath)
                    if d.startswith("run_") and os.path.isdir(os.path.join(dpath, d))]
        run_dirs.sort()
        search_root = os.path.join(dpath, run_dirs[-1]) if run_dirs else dpath

        # NEW: search inside run_*/
        pattern = os.path.join(search_root, f"{safe}_perclass_{tag}_epoch*.csv")
        files = glob.glob(pattern)

        if not files:
            print(f"[warn] no per-class CSV found for tag='{tag}' in {dpath}")
            continue

        def _epoch_num(p):
            import re, os
            m = re.search(r"_epoch(\d+)\.csv$", os.path.basename(p))
            return int(m.group(1)) if m else -1

        files.sort(key=lambda p: (_epoch_num(p), os.path.getmtime(p)))
        chosen = files[-1]
        df = pd.read_csv(chosen)

        seed_val = None
        if sd.startswith("seed"):
            try:
                seed_val = int(sd.replace("seed", ""))
            except Exception:
                seed_val = sd
        df["seed"] = seed_val if seed_val is not None else 0

        missing = [c for c in ["Model", "Class", *metrics] if c not in df.columns]
        if missing:
            print(f"[warn] missing columns {missing} in {chosen}; skipping")
            continue

        per_seed_frames.append(df)

    if not per_seed_frames:
        print("No per-seed per-class tables found to aggregate.")
        return

    all_df = pd.concat(per_seed_frames, ignore_index=True)

    out_rows = []
    for klass, g in all_df.groupby("Class"):
        for m in metrics:
            vals = g[m].astype(float).values
            mean = float(np.mean(vals)) if len(vals) > 0 else float("nan")
            if len(vals) >= 2:
                ci_low, ci_high = DescrStatsW(vals, ddof=1).tconfint_mean(alpha=0.05)
                half = float((ci_high - ci_low) / 2.0)
            else:
                half = float("nan")
            out_rows.append({
                "model": model_name,
                "tag": tag,
                "Class": klass,
                "metric": m,
                "mean": mean,
                "ci95_halfwidth": half,
                "report": f"{mean:.4f} ± {half:.4f}",
                "n_seeds": int(len(vals)),
            })

    out = pd.DataFrame(out_rows).sort_values(["Class", "metric"])
    out_csv = os.path.join(model_root, f"{safe}_perclass_{tag}_seed_agg_ci.csv")
    out.to_csv(out_csv, index=False)
    print(f"\nSaved per-class CI summary to: {out_csv}")
    print(out[["Class", "metric", "report", "n_seeds"]].to_string(index=False))




###################################################################################3


import os, re, json, glob
import numpy as np
import pandas as pd
from statsmodels.stats.api import DescrStatsW

# ---- config helpers ----
def _safe_model_name(name: str) -> str:
    return re.sub(r'[^a-zA-Z0-9_\-]+', '_', str(name)).lower()

def _latest_run_dir(seed_dir: str) -> str | None:
    runs = [d for d in os.listdir(seed_dir)
            if d.startswith("run_") and os.path.isdir(os.path.join(seed_dir, d))]
    if not runs:
        return None
    runs.sort()  # "run_YYYYmmdd_HHMMSS" sorts chronologically
    return os.path.join(seed_dir, runs[-1])

# --- pick best seed by calibration macro-F1 for full-dev (fold -1) ---
def select_best_seed_ckpt(
    save_dir: str,
    model_name: str,
    image_size: int,
    *,
    clahe: int = 1,
    tag: str = "best_f1",
    prefer_metric: str = "val_macro_f1",
    fold_id: int = 0,   # full-dev artifacts under fold0
):
    """
    Scans save_dir/<model>/img<sz>/clahe_<0|1>/fold<fold_id>[/seed*]/run_* for <tag> metrics,
    returns the best seed by `prefer_metric`.
    """
    import os, re, json, glob, torch, numpy as np

    safe = re.sub(r'[^a-zA-Z0-9_\-]+', '_', str(model_name)).lower()
    base = os.path.join(
        save_dir, safe, f"img{int(image_size)}", f"clahe_{int(clahe)}", f"fold{int(fold_id)}"
    )

    seed_dirs = glob.glob(os.path.join(base, "seed*")) or [base]

    def _latest_run(d):
        runs = [r for r in os.listdir(d) if r.startswith("run_") and os.path.isdir(os.path.join(d, r))]
        runs.sort()
        return os.path.join(d, runs[-1]) if runs else d

    best = {"seed": None, "metric": -np.inf, "ckpt_path": None, "run_dir": None}
    for sd in seed_dirs:
        m_seed = re.search(r"seed(\d+)$", os.path.basename(sd))
        seed_val = int(m_seed.group(1)) if m_seed else -1
        run_dir = _latest_run(sd)

        json_path = os.path.join(run_dir, f"{safe}_metrics_{tag}.json")
        ckpt_path = os.path.join(run_dir,  f"{safe}_{tag}.pt")

        score = None
        if os.path.exists(json_path):
            with open(json_path, "r") as f:
                meta = json.load(f)
            if prefer_metric in meta:
                score = float(meta[prefer_metric])
        elif os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu")
            if prefer_metric in ckpt:
                score = float(ckpt[prefer_metric])

        if score is not None and score > best["metric"]:
            best = {"seed": seed_val, "metric": score, "ckpt_path": ckpt_path, "run_dir": run_dir}

    if best["ckpt_path"] is None:
        raise RuntimeError(f"No candidate checkpoints found under: {base}")
    print(f"[select_best_seed_ckpt] Seed {best['seed']} selected ({prefer_metric}={best['metric']:.4f}) → {best['ckpt_path']}")
    return best



def _malignant_index_from_label_map(label_map: dict) -> int:
    # expects {'no_tumor':0,'benign':1,'malignant':2}; falls back to 2
    for k, v in label_map.items():
        if str(k).lower().strip() == "malignant":
            return int(v)
    return 2

# ---- core collection: per (fold, seed, clahe) ----
def collect_fold_seed_metrics(
    SAVE_DIR: str,
    model_name: str,
    image_size: int,
    *,
    tag: str = "best_f1",
    label_map: dict = None,   # pass LABEL_MAP from your script
):
    safe = _safe_model_name(model_name)
    base = os.path.join(SAVE_DIR, safe, f"img{int(image_size)}")
    if not os.path.isdir(base):
        raise FileNotFoundError(f"Base path not found: {base}")

    mal_idx = _malignant_index_from_label_map(label_map or {"no_tumor":0,"benign":1,"malignant":2})

    rows = []
    for clahe in (0, 1):
        clahe_dir = os.path.join(base, f"clahe_{clahe}")
        if not os.path.isdir(clahe_dir):
            continue

        # NEW: accept both layouts: with fold*/ or without
        fold_dirs = glob.glob(os.path.join(clahe_dir, "fold*"))
        if not fold_dirs:
            fold_dirs = [clahe_dir]

        for fold_dir in fold_dirs:
            base_name = os.path.basename(fold_dir)
            # (parse +/- explicitly; fallback only when there is no fold* dir)
            m_fold = re.search(r"fold(-?\d+)$", base_name)  # accepts fold0, fold1, fold-1
            fold_id = int(m_fold.group(1)) if m_fold else -1

            seed_dirs = [d for d in glob.glob(os.path.join(fold_dir, "seed*")) if os.path.isdir(d)]
            if not seed_dirs:
                # single-run (no seed folder) case
                seed_dirs = [fold_dir]

            for sd in seed_dirs:
                m_seed = re.search(r"seed(\d+)$", os.path.basename(sd))
                seed_val = int(m_seed.group(1)) if m_seed else -1

                run_dir = _latest_run_dir(sd) or sd  # fall back to sd when no run_* exists

                metrics_path = os.path.join(run_dir, f"{safe}_metrics_{tag}.json")
                if not os.path.exists(metrics_path):
                    # fallback: try to read from ckpt (if metrics json not saved)
                    ckpt_path = os.path.join(run_dir, f"{safe}_{tag}.pt")
                    if not os.path.exists(ckpt_path):
                        # skip gracefully
                        continue
                    import torch
                    ckpt = torch.load(ckpt_path, map_location="cpu")
                    data = {k: ckpt.get(k) for k in
                        ["val_macro_f1", "val_acc", "val_auroc", "val_recall_per_class"]}
                else:
                    with open(metrics_path, "r") as f:
                        data = json.load(f)

                macro_f1 = float(data.get("val_macro_f1", np.nan))
                vrc = data.get("val_recall_per_class", None)
                mal_rec = float(vrc[mal_idx]) if isinstance(vrc, (list, tuple)) and len(vrc) > mal_idx else np.nan
                # Optional: keep all class recalls if present
                rec_c0 = float(vrc[0]) if isinstance(vrc, (list, tuple)) and len(vrc) > 0 else np.nan
                rec_c1 = float(vrc[1]) if isinstance(vrc, (list, tuple)) and len(vrc) > 1 else np.nan
                rec_c2 = float(vrc[2]) if isinstance(vrc, (list, tuple)) and len(vrc) > 2 else np.nan
                val_acc  = float(data.get("val_acc",  np.nan))
                val_auc  = data.get("val_auroc", None)
                val_auc  = float(val_auc) if val_auc is not None else np.nan

                rows.append({
                    "model": model_name,
                    "image_size": int(image_size),
                    "clahe": int(clahe),
                    "fold_id": int(fold_id),
                    "seed": int(seed_val),
                    "val_macro_f1": macro_f1,
                    "malignant_recall": mal_rec,
                    "val_acc": val_acc,
                    "val_auroc": val_auc,
                    "run_dir": run_dir,
                    "recall_c0": rec_c0,
                    "recall_c1": rec_c1,
                    "recall_c2": rec_c2,
                })

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No metrics found. Check SAVE_DIR/model/img{size}/clahe_*/fold*/seed*/run_*/metrics_*.json")
    return df


# ---- summarization: per-fold means, overall with t-CIs, and paired Δ ----
def summarize_cv_tables(df: pd.DataFrame):
    import numpy as np
    from statsmodels.stats.api import DescrStatsW

    # metrics available in the seed-level df
    METRIC_MAP = {
        "macro_f1": "val_macro_f1",
        "malignant_recall": "malignant_recall",
        "acc": "val_acc",
        "auroc": "val_auroc",
    }

    # 1) per-fold means across seeds (and count seeds per fold)
    fold_means = (
        df.groupby(["model", "image_size", "clahe", "fold_id"], as_index=False)
          .agg(
              macro_f1_mean=("val_macro_f1", "mean"),
              malignant_recall_mean=("malignant_recall", "mean"),
              acc_mean=("val_acc", "mean"),
              auroc_mean=("val_auroc", "mean"),
              n_seeds=("seed", "nunique"),
          )
          .sort_values(["clahe", "fold_id"])
    )

    # 2) dev summary across folds (t-CI on fold means)
    def _mean_half_ci(x: np.ndarray):
        x = np.asarray(x, dtype=float)
        x = x[~np.isnan(x)]
        if x.size == 0:
            return np.nan, np.nan
        m = float(np.mean(x))
        if x.size >= 2:
            lo, hi = DescrStatsW(x, ddof=1).tconfint_mean(alpha=0.05)
            half = float((hi - lo) / 2.0)
        else:
            half = np.nan
        return m, half

    summary_rows = []
    for (model, img, clahe), g in fold_means.groupby(["model", "image_size", "clahe"]):
        k_folds = int(g.shape[0])
        for metric_key, col in [
            ("macro_f1", "macro_f1_mean"),
            ("malignant_recall", "malignant_recall_mean"),
            ("acc", "acc_mean"),
            ("auroc", "auroc_mean"),
        ]:
            m, h = _mean_half_ci(g[col].values)
            summary_rows.append({
                "model": model, "image_size": int(img), "clahe": int(clahe),
                "metric": metric_key, "fold_mean": m, "ci95_halfwidth": h,
                "k_folds": k_folds, "report": f"{m:.4f} ± {h:.4f}",
            })
    dev_summary = pd.DataFrame(summary_rows)

    # 3) paired Δ (+CLAHE − baseline) per metric, matched by fold_id
    deltas = []
    for (model, img), g in fold_means.groupby(["model", "image_size"]):
        for metric_key, col in [
            ("macro_f1", "macro_f1_mean"),
            ("malignant_recall", "malignant_recall_mean"),
            ("acc", "acc_mean"),
            ("auroc", "auroc_mean"),
        ]:
            pv = g.pivot(index="fold_id", columns="clahe", values=col)
            if not {0, 1}.issubset(set(pv.columns)):
                deltas.append({"model": model, "image_size": int(img), "metric": metric_key,
                               "mean_delta": np.nan, "ci95_halfwidth": np.nan,
                               "k_folds": 0, "report": "NA"})
                continue
            delta = (pv[1] - pv[0]).dropna().values
            if delta.size == 0:
                deltas.append({"model": model, "image_size": int(img), "metric": metric_key,
                               "mean_delta": np.nan, "ci95_halfwidth": np.nan,
                               "k_folds": 0, "report": "NA"})
                continue
            mean = float(np.mean(delta))
            if delta.size >= 2:
                lo, hi = DescrStatsW(delta, ddof=1).tconfint_mean(alpha=0.05)
                half = float((hi - lo) / 2.0)
            else:
                half = np.nan
            deltas.append({"model": model, "image_size": int(img), "metric": metric_key,
                           "mean_delta": mean, "ci95_halfwidth": half,
                           "k_folds": int(delta.size), "report": f"{mean:+.4f} ± {half:.4f}"})
    paired = pd.DataFrame(deltas)

    return fold_means, dev_summary, paired


def pick_best_config(dev_summary: pd.DataFrame):
    # Keep only the rows we rank on
    want = dev_summary[dev_summary["metric"].isin(["macro_f1", "malignant_recall", "acc"])]

    # Pivot to one row per (model, image_size, clahe)
    wide = want.pivot_table(index=["model","image_size","clahe"],
                            columns="metric", values="fold_mean", aggfunc="first").reset_index()

    # Sort by priority: macro_f1 desc, then malignant_recall desc, then acc desc
    wide = wide.sort_values(by=["macro_f1", "malignant_recall", "acc"],
                            ascending=[False, False, False], kind="mergesort")
    best = wide.iloc[0]
    print("Selected config:",
          f"model={best['model']}, img={int(best['image_size'])}, clahe={int(best['clahe'])} | "
          f"macroF1={best['macro_f1']:.4f}, malRec={best['malignant_recall']:.4f}, acc={best['acc']:.4f}")
    return best, wide


# ---- top-level: collect, summarize, and WRITE CSVs ----
def compare_clahe_and_save(
    SAVE_DIR: str,
    model_name: str,
    image_size: int,
    *,
    tag: str = "best_f1",
    label_map: dict = None,
    OUT_ROOT: str | None = None,
):
    from IPython.display import display
    from statsmodels.stats.api import DescrStatsW

    safe = _safe_model_name(model_name)
    root = os.path.join(SAVE_DIR, safe, f"img{int(image_size)}")
    out_dir = os.path.join(OUT_ROOT if OUT_ROOT is not None else root, "clahe_compare")
    os.makedirs(out_dir, exist_ok=True)

    # 1) Load all seeds (CV + full-dev if any)
    df_seed = collect_fold_seed_metrics(
        SAVE_DIR, model_name, image_size, tag=tag, label_map=label_map
    )

    # 2) Split: CV folds only vs full-dev sentinel (-1)
    df_seed_cv   = df_seed[df_seed["fold_id"] >= 0].copy()
    df_seed_full = df_seed[df_seed["fold_id"] == -1].copy()

    if df_seed_cv.empty:
        # Failsafe: if no CV rows exist, fall back to "all" (won't crash in edge cases)
        df_use_for_rank = df_seed.copy()
        print("[warn] No CV folds (fold_id >= 0) found; using all rows for ranking.")
    else:
        df_use_for_rank = df_seed_cv

    # 3) Summaries for CV (used for ranking best config)
    fold_means_cv, dev_summary_cv, paired_cv = summarize_cv_tables(df_use_for_rank)
    best_cv, ranked_cv = pick_best_config(dev_summary_cv)

    # 4) (Optional) Full-dev summary written separately (does NOT affect ranking)
    have_full = not df_seed_full.empty
    if have_full:
        fold_means_full, dev_summary_full, paired_full = summarize_cv_tables(df_seed_full)
    else:
        fold_means_full = dev_summary_full = paired_full = None

    # 5) Seed-level CI helper (per (fold, clahe))
    def _seed_ci(series):
        vals = pd.to_numeric(series, errors="coerce").dropna().values
        if vals.size == 0:
            return np.nan, np.nan
        mean = float(np.mean(vals))
        if vals.size >= 2:
            lo, hi = DescrStatsW(vals, ddof=1).tconfint_mean(alpha=0.05)
            half = float((hi - lo) / 2.0)
        else:
            half = np.nan
        return mean, half

    def _build_seed_summary(df_in):
        if df_in.empty:
            return pd.DataFrame(columns=["clahe","fold_id","metric","seed_mean","seed_ci95_halfwidth","n_seeds"])
        rows = []
        for (clahe, fold_id), g in df_in.groupby(["clahe", "fold_id"]):
            for met_key in ["val_macro_f1", "malignant_recall", "val_acc", "val_auroc"]:
                mean, half = _seed_ci(g[met_key])
                rows.append({
                    "clahe": int(clahe),
                    "fold_id": int(fold_id),
                    "metric": met_key.replace("val_", ""),
                    "seed_mean": mean,
                    "seed_ci95_halfwidth": half,
                    "n_seeds": int(g["seed"].nunique())
                })
        return pd.DataFrame(rows)

    seed_summary_cv = _build_seed_summary(df_use_for_rank)
    seed_summary_full = _build_seed_summary(df_seed_full) if have_full else None

    # 6) Save CSVs — CV-only are the primary artifacts
    seed_all_csv   = os.path.join(out_dir, f"{safe}_fold_seed_metrics_all_{tag}.csv")
    seed_cv_csv    = os.path.join(out_dir, f"{safe}_fold_seed_metrics_cv_{tag}.csv")
    fold_cv_csv    = os.path.join(out_dir, f"{safe}_fold_means_cv_{tag}.csv")
    dev_cv_csv     = os.path.join(out_dir, f"{safe}_dev_summary_cv_{tag}.csv")
    delta_cv_csv   = os.path.join(out_dir, f"{safe}_paired_delta_cv_{tag}.csv")
    seed_ci_cv_csv = os.path.join(out_dir, f"{safe}_seed_summary_cv_{tag}.csv")
    ranked_cv_csv  = os.path.join(out_dir, f"{safe}_ranked_cv_{tag}.csv")

    # Save seed-level raw tables
    df_seed.to_csv(seed_all_csv, index=False)
    df_use_for_rank.to_csv(seed_cv_csv, index=False)

    # Save CV summaries
    fold_means_cv.to_csv(fold_cv_csv, index=False)
    dev_summary_cv.to_csv(dev_cv_csv, index=False)
    paired_cv.to_csv(delta_cv_csv, index=False)
    seed_summary_cv.to_csv(seed_ci_cv_csv, index=False)
    ranked_cv.to_csv(ranked_cv_csv, index=False)

    print("\nSaved CV-only artifacts:")
    print("\n".join([
        f"- {seed_cv_csv}",
        f"- {fold_cv_csv}",
        f"- {dev_cv_csv}",
        f"- {delta_cv_csv}",
        f"- {seed_ci_cv_csv}",
        f"- {ranked_cv_csv}",
    ]))
    print("\n(Also saved all-rows seed table for reference)")
    print(f"- {seed_all_csv}")

    # If full-dev is present, save it separately for reference
    if have_full:
        fold_full_csv    = os.path.join(out_dir, f"{safe}_fold_means_full_{tag}.csv")
        dev_full_csv     = os.path.join(out_dir, f"{safe}_dev_summary_full_{tag}.csv")
        delta_full_csv   = os.path.join(out_dir, f"{safe}_paired_delta_full_{tag}.csv")
        seed_ci_full_csv = os.path.join(out_dir, f"{safe}_seed_summary_full_{tag}.csv")

        fold_means_full.to_csv(fold_full_csv, index=False)
        dev_summary_full.to_csv(dev_full_csv, index=False)
        paired_full.to_csv(delta_full_csv, index=False)
        seed_summary_full.to_csv(seed_ci_full_csv, index=False)

        print("\nSaved full-dev artifacts (not used for ranking):")
        print("\n".join([
            f"- {fold_full_csv}",
            f"- {dev_full_csv}",
            f"- {delta_full_csv}",
            f"- {seed_ci_full_csv}",
        ]))

    # 7) Pretty displays — CV-only for ranking/eyeballing
    try:
        print("\nSeed-level CI by (fold, clahe) — CV only:")
        display(seed_summary_cv[["clahe","fold_id","metric","seed_mean","seed_ci95_halfwidth","n_seeds"]])
    except Exception:
        pass

    try:
        f1_pivot_cv = fold_means_cv.pivot_table(
            index="fold_id", columns="clahe", values="macro_f1_mean"
        ).rename(columns={0: "baseline", 1: "clahe"})
        f1_pivot_cv["delta"] = f1_pivot_cv["clahe"] - f1_pivot_cv["baseline"]
        print("\nFold macro-F1 (mean over seeds) — CV only:")
        display(f1_pivot_cv.round(4))
    except Exception:
        pass

    print("\nDev summary (fold means ± 95% CI) — CV only:")
    try:
        display(dev_summary_cv[["clahe","metric","report","k_folds"]])
    except Exception:
        pass

    print("\nPaired Δ (+CLAHE − baseline) over folds — CV only:")
    try:
        display(paired_cv[["metric","report","k_folds"]])
    except Exception:
        pass

    print("\nTop-5 ranked configs (CV folds only; ranked by macro-F1, malignant_recall, acc):")
    try:
        display(ranked_cv.head(5))
    except Exception:
        pass

    # 8) Return CV-only tables to keep downstream code focused on CV
    return df_use_for_rank, fold_means_cv, dev_summary_cv, paired_cv



#############################################################################################




if __name__ == "__main__":

    # Load train and test splits
    train_df = pd.read_excel(TRAIN_SPLIT_XLSX)
    test_df = pd.read_excel(TEST_SPLIT_XLSX)

    # Ensure the first column contains the image filenames
    train_filenames = train_df.iloc[:, 0].tolist()  
    test_filenames = test_df.iloc[:, 0].tolist() 

    train_dataset = BoneTumorDataset(
    TRAIN_SPLIT_XLSX, IMAGES_FOLDER, ANNOTATIONS_FOLDER,
    transform=train_transformations(image_size=600, use_clahe=True),
    return_tumor_name=True,
    verbose=True
    )


    test_dataset = BoneTumorDataset(
        TEST_SPLIT_XLSX, IMAGES_FOLDER, ANNOTATIONS_FOLDER,
        transform=test_transformations(image_size=600),
        return_tumor_name=True,
        verbose=True
    )

    # Run to verify dataset loading
    def check_paths_readable(paths: list) -> bool:
        """
        Checks if all given paths are readable and prints the status for each.

        Args:
            paths: A list of strings, where each string is a file or directory path.

        Returns:
            True if all paths exist and are readable, False otherwise.
        """
        all_paths_readable = True
        for path in paths:
            if not os.path.exists(path):
                print(f"ERROR: The path does not exist: {path}")
                all_paths_readable = False
            elif not os.access(path, os.R_OK):
                print(f"ERROR: The path exists but is not readable: {path}")
                all_paths_readable = False
        
        return all_paths_readable


    def find_files_with_multiple_labels(ANNOTATIONS_FOLDER):
        """
        Scans a directory of JSON files to find images with more than one unique label.
        """
        if not os.path.isdir(ANNOTATIONS_FOLDER):
            print(f"Error: The annotations folder was not found at {ANNOTATIONS_FOLDER}")
            return

        json_files = [f for f in os.listdir(ANNOTATIONS_FOLDER) if f.endswith('.json')]
        
        files_with_multiple_labels = defaultdict(list)
        total_files_processed = len(json_files)

        for json_file in json_files:
            json_file_path = os.path.join(ANNOTATIONS_FOLDER, json_file)
            try:
                with open(json_file_path, 'r') as file:
                    data = json.load(file)
                    
                    # Get a set of unique labels in the current file
                    labels = {shape['label'] for shape in data.get('shapes', []) if 'label' in shape}
                    
                    if len(labels) > 1:
                        files_with_multiple_labels[json_file].extend(list(labels))
                        
            except json.JSONDecodeError:
                print(f"Warning: Could not decode JSON from {json_file}")
                continue
            except Exception as e:
                print(f"An unexpected error occurred with file {json_file}: {e}")
                continue
        
        print()
        print(f"Total JSON files processed: {total_files_processed}")
        
        if files_with_multiple_labels:
            print("\nFiles with multiple unique labels:")
            for filename, labels_found in files_with_multiple_labels.items():
                print(f"- {filename}: {len(labels_found)} unique labels ({', '.join(labels_found)})")
        else:
            print("\nNo files with multiple unique labels were found.")


    def dataset_info(dataset, name="Dataset", show_fine=True, max_types=30):
            print(f"\n📊 {name} Info")
            print(f"Total images: {len(dataset)}")

            # Coarse labels (no image reads)
            labels = [lid for _, lid in dataset.data_list]
            counts = Counter(labels)
            inv_label_map = {v: k for k, v in LABEL_MAP.items()}
            for lid in sorted(counts):
                print(f"  {inv_label_map.get(lid, str(lid))}: {counts[lid]}")

            # Optional fine-grained tumor name stats (if present)
            if not show_fine:
                return

            tumor_names = getattr(dataset, "tumor_names", None)
            if not tumor_names or len(tumor_names) != len(dataset):
                return  # nothing to do / not aligned with data_list

            # Normalize names; exclude explicit "no_tumor"
            fine = [ (n or "").strip().lower() for n in tumor_names ]
            fine = [ n for n in fine if n and n != "no_tumor" ]

            if not fine:
                return

            total = len(dataset)
            n_tumor_imgs = len(fine)
            print(f"  Tumor images (have a tumor name): {n_tumor_imgs} ({n_tumor_imgs/total:.1%} of dataset)")

            fine_counts = Counter(fine)

            # Benign/Malignant from tumor names (may differ from coarse if any unknowns exist)
            benign_from_names = sum(c for t, c in fine_counts.items() if get_tumor_classification(t) == "benign")
            malignant_from_names = sum(c for t, c in fine_counts.items() if get_tumor_classification(t) == "malignant")
            unknown_from_names = sum(c for t, c in fine_counts.items() if get_tumor_classification(t) == "unknown")

            if unknown_from_names:
                unknown_unique = sum(1 for t in fine_counts if get_tumor_classification(t) == "unknown")
                print(f"    unknown labels: {unknown_from_names} (unique: {unknown_unique})")

            # Per-type breakdown (top N by count)
            print("  Tumor type breakdown:")
            for i, (t, c) in enumerate(sorted(fine_counts.items(), key=lambda x: (-x[1], x[0]))):
                if i >= max_types:
                    print(f"    ... (+{len(fine_counts) - max_types} more)")
                    break
                print(f"    - {t}: {c}")


    def loader_info(loader, name="Loader"):
        print(f"\n🌀 {name} Info")
        ds_len = len(loader.dataset)
        bs = loader.batch_size or 1
        print(f"Total batches: {math.ceil(ds_len / bs)}")
        print(f"Configured batch size: {bs}")


    def verify_all_images(dataset, limit=None):
        print("\n🧪 Verifying images by actually opening them with PIL...")
        bad = []
        for i, (path, _) in enumerate(dataset.data_list):
            if limit and i >= limit:
                break
            try:
                with Image.open(path) as im:
                    im.verify()  # quick structural check
            except Exception as e:
                bad.append((path, str(e)))
        if bad:
            print(f"⚠ Found {len(bad)} problematic files:")
            for p, e in bad[:20]:
                print(f"  - {os.path.basename(p)} -> {e}")
            if len(bad) > 20:
                print(f"  ...and {len(bad)-20} more")
        else:
            print("✅ All checked files opened cleanly.")


    def _extract_image(sample):
        # Handles: (img, label), (img, label, name), {"image": img, ...}, or even just img
        if isinstance(sample, torch.Tensor):
            return sample
        if isinstance(sample, dict):
            # preferred keys
            for k in ("image", "img", "x"):
                if k in sample:
                    return sample[k]
            # fallback: first tensor-like value
            for v in sample.values():
                if isinstance(v, torch.Tensor):
                    return v
            raise ValueError("Could not find image tensor in dict sample.")
        if isinstance(sample, Sequence) and len(sample) > 0:
            return sample[0]  # assume first element is the image
        raise TypeError(f"Unsupported sample type: {type(sample)}")


    def check_dataset_channels(dataset, num_samples=10, expected_channels=3):
        n = min(num_samples, len(dataset))
        for i in range(n):
            sample = dataset[i]
            img = _extract_image(sample)

            if not isinstance(img, torch.Tensor):
                raise TypeError(f"Sample {i}: image is {type(img)}, expected torch.Tensor after transforms.")

            if img.ndim != 3:
                raise ValueError(f"Sample {i}: got shape {tuple(img.shape)}, expected [C,H,W].")

            c, h, w = img.shape
            if c != expected_channels:
                raise ValueError(f"Sample {i}: got {c} channels, expected {expected_channels}.")

            if not torch.is_floating_point(img):
                raise TypeError(f"Sample {i}: dtype {img.dtype}, expected floating point.")
        
        print()
        print(f"✅ Checked {n} samples: all are float tensors with shape [{expected_channels}, H, W].")


    # Define your paths here
    paths_to_check = [
        IMAGES_FOLDER,
        ANNOTATIONS_FOLDER,
        TRAIN_SPLIT_XLSX,
        TEST_SPLIT_XLSX
    ]


    # Run the check
    if check_paths_readable(paths_to_check):
        print("\nAll required files and folders are accessible.")
    else:
        print("\nOne or more files or folders are not accessible. Please check the paths and permissions.")


    # Count the number of .jpeg files in the images folder
    try:
        jpeg_files = [f for f in os.listdir(IMAGES_FOLDER) if f.endswith(('.jpeg', '.jpg'))]
        num_jpeg_files = len(jpeg_files)
        print(f"\nNumber of JPEG files in the images folder: {num_jpeg_files}")
    except FileNotFoundError:
        print(f"\nERROR: The images folder was not found at {IMAGES_FOLDER}")


    # Print the number of filenames in each list
    print(f"\nNumber of names in train_filenames: {len(train_filenames)}")
    print(f"Number of names in test_filenames: {len(test_filenames)}")
    print(f"Total number of names in both lists: {len(train_filenames) + len(test_filenames)}")
    print(f"Is there any overlap between train and test filenames? {'Yes' if set(train_filenames) & set(test_filenames) else 'No'}")
    print(f"Is the total number of filenames equal to the number of JPEG files? {'Yes' if (len(train_filenames) + len(test_filenames)) == num_jpeg_files else 'No'}")


    # Count the number of .json files in the annotations folder
    try:
        json_files = [f for f in os.listdir(ANNOTATIONS_FOLDER) if f.endswith('.json')]
        num_json_files = len(json_files)
        print(f"\nNumber of JSON files in the annotations folder: {num_json_files}")

        label_counts = defaultdict(int)
        json_files = [f for f in os.listdir(ANNOTATIONS_FOLDER) if f.endswith('.json')]

        print(f"Number of JSON files processed: {len(json_files)}")

        for json_file in json_files:
            json_file_path = os.path.join(ANNOTATIONS_FOLDER, json_file)
            with open(json_file_path, 'r') as file:
                data = json.load(file)
                
                # Use .get() to safely access 'shapes' and loop through the list
                for shape in data.get('shapes', []):
                    # Check for the 'label' key and ensure it has a value before counting
                    if 'label' in shape and shape['label']:
                        label_counts[shape['label']] += 1

        print("\nCounts of different tumor labels found in annotations:")

        # Initialize counters for benign and malignant tumors
        benign_tumor_count = 0
        malignant_tumor_count = 0

        # Loop through the specific tumor label counts and classify them
        for label, count in label_counts.items():
            classification = get_tumor_classification(label)
            if classification == 'benign':
                benign_tumor_count += count
            elif classification == 'malignant':
                malignant_tumor_count += count

        print("\nTotal counts for benign/malignant classifications:")
        print(f"  - Benign Tumors: {benign_tumor_count}")
        print(f"  - Malignant Tumors: {malignant_tumor_count}")
        print()

        for label, count in sorted(label_counts.items()):
            print(f"  - {label}: {count}")

        # Use the new function to classify each tumor type
        print("\nSubclassification of tumor labels:")
        for label in sorted(label_counts.keys()):
            classification = get_tumor_classification(label)
            print(f"  - '{label}': {classification}")   

        find_files_with_multiple_labels(ANNOTATIONS_FOLDER)

    except FileNotFoundError:
        print(f"\nERROR: The annotations folder was not found at {ANNOTATIONS_FOLDER}")
    except json.JSONDecodeError as e:
        print(f"\nERROR: Could not decode JSON from a file. Details: {e}")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")


    # These counts should match the number of filenames in train and test lists
    if num_jpeg_files == len(train_filenames) + len(test_filenames):
        print("\nThe number of JPEG files matches the total number of filenames in train and test lists.")
    else:
        print("\nWARNING: The number of JPEG files does not match the total number of filenames in train and test lists.")


    # Calculate the number of tumor and no tumor images, which is the total number of images minus the number of annotations
    num_tumor_images = num_json_files
    num_no_tumor_images = num_jpeg_files - num_json_files
    print(f"\nNumber of tumor images: {num_tumor_images}")
    print(f"Number of no tumor images: {num_no_tumor_images}")


    verify_all_images(train_dataset)
    verify_all_images(test_dataset)


    # Show dataset stats
    dataset_info(train_dataset, "Train Set")
    dataset_info(test_dataset, "Test Set")


    check_dataset_channels(train_dataset, num_samples=20)
    check_dataset_channels(test_dataset, num_samples=20)


    # Run to Display Random Sample Images from the Dataset

    # import matplotlib.pyplot as plt
    # import torch
    # import random

    # Function to display random images without affecting experiment reproducibility
    def show_sample_images(dataset, num_images=5):
        fig, axes = plt.subplots(1, num_images, figsize=(15, 5))

        # Select random indices WITHOUT changing the global experiment seed
        random_indices = random.sample(range(len(dataset)), num_images)

        for i, idx in enumerate(random_indices):
            image, tumor_presence, tumor_type = dataset[idx]

            # Convert PyTorch tensor (C, H, W) → NumPy (H, W, C)
            if isinstance(image, torch.Tensor):
                image = image.permute(1, 2, 0).numpy()

            axes[i].imshow(image)
            axes[i].axis("off")
            axes[i].set_title(f"{tumor_presence}\n{tumor_type}", fontsize=10)

        plt.show()

    # 📌 Display random sample images without affecting experiment randomness
    print("📌 Displaying random sample images from the dataset:")
    show_sample_images(train_dataset)

# %%
