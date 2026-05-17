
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