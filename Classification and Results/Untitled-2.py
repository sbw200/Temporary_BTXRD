# %%
# !pip install torch torchvision pandas numpy matplotlib scikit-learn opencv-python seaborn tqdm

# %%
# 📌 Import Required Libraries
import torch
import torchvision
import math
import numpy as np
import random
import pandas as pd
import os
import json
import cv2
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
from PIL import Image
import torch
import torchvision.transforms.functional as TF
#import albumentations as A
#from albumentations.pytorch import ToTensorV2
import cv2
from collections import Counter, defaultdict
from collections.abc import Sequence
import torch.nn.functional as F
from torch.cuda.amp import autocast
import torch
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import accuracy_score, f1_score
import os
import json
from datetime import datetime
from copy import deepcopy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler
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

# Load train and test splits
train_df = pd.read_excel(TRAIN_SPLIT_XLSX)
test_df = pd.read_excel(TEST_SPLIT_XLSX)

# Ensure the first column contains the image filenames
train_filenames = train_df.iloc[:, 0].tolist()  
test_filenames = test_df.iloc[:, 0].tolist() 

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
                 transform=None, return_tumor_name=False):
        self.images_folder = images_folder
        self.annotations_folder = annotations_folder
        self.transform = transform
        self.return_tumor_name = return_tumor_name
        self.data_list = []
        self.tumor_names = []
        self.skipped_files = []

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

            label = 'no_tumor'
            tumor_name = 'no_tumor'
            if os.path.exists(annotation_path):
                try:
                    with open(annotation_path, 'r') as f:
                        data = json.load(f)
                    tumor_labels = [s.get('label') for s in data.get('shapes', []) if 'label' in s]
                    if tumor_labels:
                        tumor_name = tumor_labels[0]
                        classification = get_tumor_classification(tumor_name)
                        if classification != 'unknown':
                            label = classification
                except (json.JSONDecodeError, KeyError):
                    print(f"Warning: Failed to process annotation {json_filename}. Using 'no_tumor'.")

            label_id = LABEL_MAP[label]
            self.data_list.append((image_path, label_id))
            self.tumor_names.append(tumor_name)

        if self.skipped_files:
            n_missing = sum(1 for _, r in self.skipped_files if r == "missing_image")
            print(f"Note: Could not resolve {n_missing} images by stem in {self.images_folder}. "
                  f"Example: {self.skipped_files[0][0]}")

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


def train_transformations(image_size=32, mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5), *, use_clahe=True):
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



def test_transformations(image_size=512, mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5), *, use_clahe=True):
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
# train_dataset = BoneTumorDataset(
# TRAIN_SPLIT_XLSX, IMAGES_FOLDER, ANNOTATIONS_FOLDER,
# transform=train_transformations(image_size=600, use_clahe=True),
# return_tumor_name=True
# )


# test_dataset = BoneTumorDataset(
#     TEST_SPLIT_XLSX, IMAGES_FOLDER, ANNOTATIONS_FOLDER,
#     transform=test_transformations(image_size=600),
#     return_tumor_name=True
# )

# %%
# # Run to verify dataset loading
# def check_paths_readable(paths: list) -> bool:
#     """
#     Checks if all given paths are readable and prints the status for each.

#     Args:
#         paths: A list of strings, where each string is a file or directory path.

#     Returns:
#         True if all paths exist and are readable, False otherwise.
#     """
#     all_paths_readable = True
#     for path in paths:
#         if not os.path.exists(path):
#             print(f"ERROR: The path does not exist: {path}")
#             all_paths_readable = False
#         elif not os.access(path, os.R_OK):
#             print(f"ERROR: The path exists but is not readable: {path}")
#             all_paths_readable = False
    
#     return all_paths_readable


# def find_files_with_multiple_labels(annotations_folder):
#     """
#     Scans a directory of JSON files to find images with more than one unique label.
#     """
#     if not os.path.isdir(annotations_folder):
#         print(f"Error: The annotations folder was not found at {annotations_folder}")
#         return

#     json_files = [f for f in os.listdir(annotations_folder) if f.endswith('.json')]
    
#     files_with_multiple_labels = defaultdict(list)
#     total_files_processed = len(json_files)

#     for json_file in json_files:
#         json_file_path = os.path.join(annotations_folder, json_file)
#         try:
#             with open(json_file_path, 'r') as file:
#                 data = json.load(file)
                
#                 # Get a set of unique labels in the current file
#                 labels = {shape['label'] for shape in data.get('shapes', []) if 'label' in shape}
                
#                 if len(labels) > 1:
#                     files_with_multiple_labels[json_file].extend(list(labels))
                    
#         except json.JSONDecodeError:
#             print(f"Warning: Could not decode JSON from {json_file}")
#             continue
#         except Exception as e:
#             print(f"An unexpected error occurred with file {json_file}: {e}")
#             continue
    
#     print()
#     print(f"Total JSON files processed: {total_files_processed}")
    
#     if files_with_multiple_labels:
#         print("\nFiles with multiple unique labels:")
#         for filename, labels_found in files_with_multiple_labels.items():
#             print(f"- {filename}: {len(labels_found)} unique labels ({', '.join(labels_found)})")
#     else:
#         print("\nNo files with multiple unique labels were found.")


# def dataset_info(dataset, name="Dataset", show_fine=True, max_types=30):
#         print(f"\n📊 {name} Info")
#         print(f"Total images: {len(dataset)}")

#         # Coarse labels (no image reads)
#         labels = [lid for _, lid in dataset.data_list]
#         counts = Counter(labels)
#         inv_label_map = {v: k for k, v in LABEL_MAP.items()}
#         for lid in sorted(counts):
#             print(f"  {inv_label_map.get(lid, str(lid))}: {counts[lid]}")

#         # Optional fine-grained tumor name stats (if present)
#         if not show_fine:
#             return

#         tumor_names = getattr(dataset, "tumor_names", None)
#         if not tumor_names or len(tumor_names) != len(dataset):
#             return  # nothing to do / not aligned with data_list

#         # Normalize names; exclude explicit "no_tumor"
#         fine = [ (n or "").strip().lower() for n in tumor_names ]
#         fine = [ n for n in fine if n and n != "no_tumor" ]

#         if not fine:
#             return

#         total = len(dataset)
#         n_tumor_imgs = len(fine)
#         print(f"  Tumor images (have a tumor name): {n_tumor_imgs} ({n_tumor_imgs/total:.1%} of dataset)")

#         fine_counts = Counter(fine)

#         # Benign/Malignant from tumor names (may differ from coarse if any unknowns exist)
#         benign_from_names = sum(c for t, c in fine_counts.items() if get_tumor_classification(t) == "benign")
#         malignant_from_names = sum(c for t, c in fine_counts.items() if get_tumor_classification(t) == "malignant")
#         unknown_from_names = sum(c for t, c in fine_counts.items() if get_tumor_classification(t) == "unknown")

#         if unknown_from_names:
#             unknown_unique = sum(1 for t in fine_counts if get_tumor_classification(t) == "unknown")
#             print(f"    unknown labels: {unknown_from_names} (unique: {unknown_unique})")

#         # Per-type breakdown (top N by count)
#         print("  Tumor type breakdown:")
#         for i, (t, c) in enumerate(sorted(fine_counts.items(), key=lambda x: (-x[1], x[0]))):
#             if i >= max_types:
#                 print(f"    ... (+{len(fine_counts) - max_types} more)")
#                 break
#             print(f"    - {t}: {c}")


# def loader_info(loader, name="Loader"):
#     print(f"\n🌀 {name} Info")
#     ds_len = len(loader.dataset)
#     bs = loader.batch_size or 1
#     print(f"Total batches: {math.ceil(ds_len / bs)}")
#     print(f"Configured batch size: {bs}")


# def verify_all_images(dataset, limit=None):
#     print("\n🧪 Verifying images by actually opening them with PIL...")
#     bad = []
#     for i, (path, _) in enumerate(dataset.data_list):
#         if limit and i >= limit:
#             break
#         try:
#             with Image.open(path) as im:
#                 im.verify()  # quick structural check
#         except Exception as e:
#             bad.append((path, str(e)))
#     if bad:
#         print(f"⚠ Found {len(bad)} problematic files:")
#         for p, e in bad[:20]:
#             print(f"  - {os.path.basename(p)} -> {e}")
#         if len(bad) > 20:
#             print(f"  ...and {len(bad)-20} more")
#     else:
#         print("✅ All checked files opened cleanly.")


# def _extract_image(sample):
#     # Handles: (img, label), (img, label, name), {"image": img, ...}, or even just img
#     if isinstance(sample, torch.Tensor):
#         return sample
#     if isinstance(sample, dict):
#         # preferred keys
#         for k in ("image", "img", "x"):
#             if k in sample:
#                 return sample[k]
#         # fallback: first tensor-like value
#         for v in sample.values():
#             if isinstance(v, torch.Tensor):
#                 return v
#         raise ValueError("Could not find image tensor in dict sample.")
#     if isinstance(sample, Sequence) and len(sample) > 0:
#         return sample[0]  # assume first element is the image
#     raise TypeError(f"Unsupported sample type: {type(sample)}")


# def check_dataset_channels(dataset, num_samples=10, expected_channels=3):
#     n = min(num_samples, len(dataset))
#     for i in range(n):
#         sample = dataset[i]
#         img = _extract_image(sample)

#         if not isinstance(img, torch.Tensor):
#             raise TypeError(f"Sample {i}: image is {type(img)}, expected torch.Tensor after transforms.")

#         if img.ndim != 3:
#             raise ValueError(f"Sample {i}: got shape {tuple(img.shape)}, expected [C,H,W].")

#         c, h, w = img.shape
#         if c != expected_channels:
#             raise ValueError(f"Sample {i}: got {c} channels, expected {expected_channels}.")

#         if not torch.is_floating_point(img):
#             raise TypeError(f"Sample {i}: dtype {img.dtype}, expected floating point.")
    
#     print()
#     print(f"✅ Checked {n} samples: all are float tensors with shape [{expected_channels}, H, W].")


# # Define your paths here
# paths_to_check = [
#     IMAGES_FOLDER,
#     ANNOTATIONS_FOLDER,
#     TRAIN_SPLIT_XLSX,
#     TEST_SPLIT_XLSX
# ]


# # Run the check
# if check_paths_readable(paths_to_check):
#     print("\nAll required files and folders are accessible.")
# else:
#     print("\nOne or more files or folders are not accessible. Please check the paths and permissions.")


# # Count the number of .jpeg files in the images folder
# try:
#     jpeg_files = [f for f in os.listdir(IMAGES_FOLDER) if f.endswith(('.jpeg', '.jpg'))]
#     num_jpeg_files = len(jpeg_files)
#     print(f"\nNumber of JPEG files in the images folder: {num_jpeg_files}")
# except FileNotFoundError:
#     print(f"\nERROR: The images folder was not found at {IMAGES_FOLDER}")


# # Print the number of filenames in each list
# print(f"\nNumber of names in train_filenames: {len(train_filenames)}")
# print(f"Number of names in test_filenames: {len(test_filenames)}")
# print(f"Total number of names in both lists: {len(train_filenames) + len(test_filenames)}")
# print(f"Is there any overlap between train and test filenames? {'Yes' if set(train_filenames) & set(test_filenames) else 'No'}")
# print(f"Is the total number of filenames equal to the number of JPEG files? {'Yes' if (len(train_filenames) + len(test_filenames)) == num_jpeg_files else 'No'}")


# # Count the number of .json files in the annotations folder
# try:
#     json_files = [f for f in os.listdir(ANNOTATIONS_FOLDER) if f.endswith('.json')]
#     num_json_files = len(json_files)
#     print(f"\nNumber of JSON files in the annotations folder: {num_json_files}")

#     label_counts = defaultdict(int)
#     json_files = [f for f in os.listdir(ANNOTATIONS_FOLDER) if f.endswith('.json')]

#     print(f"Number of JSON files processed: {len(json_files)}")

#     for json_file in json_files:
#         json_file_path = os.path.join(ANNOTATIONS_FOLDER, json_file)
#         with open(json_file_path, 'r') as file:
#             data = json.load(file)
            
#             # Use .get() to safely access 'shapes' and loop through the list
#             for shape in data.get('shapes', []):
#                 # Check for the 'label' key and ensure it has a value before counting
#                 if 'label' in shape and shape['label']:
#                     label_counts[shape['label']] += 1

#     print("\nCounts of different tumor labels found in annotations:")

#     # Initialize counters for benign and malignant tumors
#     benign_tumor_count = 0
#     malignant_tumor_count = 0

#     # Loop through the specific tumor label counts and classify them
#     for label, count in label_counts.items():
#         classification = get_tumor_classification(label)
#         if classification == 'benign':
#             benign_tumor_count += count
#         elif classification == 'malignant':
#             malignant_tumor_count += count

#     print("\nTotal counts for benign/malignant classifications:")
#     print(f"  - Benign Tumors: {benign_tumor_count}")
#     print(f"  - Malignant Tumors: {malignant_tumor_count}")
#     print()

#     for label, count in sorted(label_counts.items()):
#         print(f"  - {label}: {count}")

#     # Use the new function to classify each tumor type
#     print("\nSubclassification of tumor labels:")
#     for label in sorted(label_counts.keys()):
#         classification = get_tumor_classification(label)
#         print(f"  - '{label}': {classification}")   

#     find_files_with_multiple_labels(ANNOTATIONS_FOLDER)

# except FileNotFoundError:
#     print(f"\nERROR: The annotations folder was not found at {ANNOTATIONS_FOLDER}")
# except json.JSONDecodeError as e:
#     print(f"\nERROR: Could not decode JSON from a file. Details: {e}")
# except Exception as e:
#     print(f"\nAn unexpected error occurred: {e}")


# # These counts should match the number of filenames in train and test lists
# if num_jpeg_files == len(train_filenames) + len(test_filenames):
#     print("\nThe number of JPEG files matches the total number of filenames in train and test lists.")
# else:
#     print("\nWARNING: The number of JPEG files does not match the total number of filenames in train and test lists.")


# # Calculate the number of tumor and no tumor images, which is the total number of images minus the number of annotations
# num_tumor_images = num_json_files
# num_no_tumor_images = num_jpeg_files - num_json_files
# print(f"\nNumber of tumor images: {num_tumor_images}")
# print(f"Number of no tumor images: {num_no_tumor_images}")


# verify_all_images(train_dataset)
# verify_all_images(test_dataset)


# # Show dataset stats
# dataset_info(train_dataset, "Train Set")
# dataset_info(test_dataset, "Test Set")


# check_dataset_channels(train_dataset, num_samples=20)
# check_dataset_channels(test_dataset, num_samples=20)

# %%
# # Run to Display Random Sample Images from the Dataset

# # import matplotlib.pyplot as plt
# # import torch
# # import random

# # Function to display random images without affecting experiment reproducibility
# def show_sample_images(dataset, num_images=5):
#     fig, axes = plt.subplots(1, num_images, figsize=(15, 5))

#     # Select random indices WITHOUT changing the global experiment seed
#     random_indices = random.sample(range(len(dataset)), num_images)

#     for i, idx in enumerate(random_indices):
#         image, tumor_presence, tumor_type = dataset[idx]

#         # Convert PyTorch tensor (C, H, W) → NumPy (H, W, C)
#         if isinstance(image, torch.Tensor):
#             image = image.permute(1, 2, 0).numpy()

#         axes[i].imshow(image)
#         axes[i].axis("off")
#         axes[i].set_title(f"{tumor_presence}\n{tumor_type}", fontsize=10)

#     plt.show()

# # 📌 Display random sample images without affecting experiment randomness
# print("📌 Displaying random sample images from the dataset:")
# show_sample_images(train_dataset)

# %%
# List of (model name, weights enum)
model_list = [
    ("ResNet152", models.ResNet152_Weights.DEFAULT),
    ("efficientnet_v2_M", models.EfficientNet_V2_M_Weights.IMAGENET1K_V1),
    ("efficientnet_v2_1", models.EfficientNet_V2_L_Weights.IMAGENET1K_V1),
    ("efficientnet_b5", models.EfficientNet_B5_Weights.DEFAULT),
    ("efficientnet_b6", models.EfficientNet_B6_Weights.DEFAULT),
    ("efficientnet_b7", models.EfficientNet_B7_Weights.DEFAULT),
    ("ConvNeXt_Large", models.ConvNeXt_Large_Weights.DEFAULT),
    ("Swin_V2_B", models.Swin_V2_B_Weights.IMAGENET1K_V1),
    ("MaxVit_T", models.MaxVit_T_Weights.IMAGENET1K_V1),
    ("MobileNet_V3_Large", models.MobileNet_V3_Large_Weights.DEFAULT),
]

for name, weights in model_list:
    tfms = weights.transforms()
    print(f"--- {name} ---")
    print(" Mean:", tfms.mean)
    print(" Std:", tfms.std)
    print(" Image size:", tfms.crop_size)
    print()


# %%
# 📌 Create DataLoaders for both configurations
# train_loader_with_clahe = DataLoader(train_dataset, batch_size=16, shuffle=True)
# test_loader_with_clahe = DataLoader(test_dataset, batch_size=16)

# %%
def get_model(model_name, num_classes, pretrained=True):
    if model_name == "ResNet152":
        model = models.resnet152(weights=models.ResNet152_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == "efficientnet_v2_M":
        model = models.efficientnet_v2_m(weights=models.EfficientNet_V2_M_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif model_name == "efficientnet_v2_1":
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
    model.eval()
    running_loss, total = 0.0, 0
    all_probs, all_preds, all_labels, all_tumor_names = [], [], [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating", leave=False, dynamic_ncols=True):
            images, labels, tumor_names = batch
            images, labels = images.to(device), labels.to(device)

            with autocast():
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

    avg_loss = running_loss / total
    acc      = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    per_f1   = f1_score(all_labels, all_preds, average=None)
    cm       = confusion_matrix(all_labels, all_preds)

    # precision & recall (macro / weighted / per-class)
    p_macro, r_macro, _, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )
    p_weighted, r_weighted, _, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted', zero_division=0
    )
    p_per, r_per, _, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None, zero_division=0
    )
    # overall single-number (micro) precision/recall
    p_micro, r_micro, _, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='micro', zero_division=0
    )

    # Explicit alias: per-class "accuracy among true class-k" == recall per class
    acc_per_class_true = r_per.copy()

    try:
        auroc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
    except ValueError:
        auroc = None

    metrics = {
        "val_loss": avg_loss,
        "val_acc": acc,
        "val_macro_f1": macro_f1,
        "val_per_class_f1": per_f1,
        "val_confusion_matrix": cm,
        "val_auroc": auroc,
        # precision/recall
        "val_precision_macro": float(p_macro),
        "val_recall_macro": float(r_macro),
        "val_precision_weighted": float(p_weighted),
        "val_recall_weighted": float(r_weighted),
        "val_precision_micro": float(p_micro),
        "val_recall_micro": float(r_micro),
        "val_precision_per_class": p_per.tolist(),
        "val_recall_per_class": r_per.tolist(),
        "val_support_per_class": support.tolist(),
        # per-class accuracies (alias of per-class recall)
        "val_acc_per_class": acc_per_class_true.tolist(),
    }

    predictions = {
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

        optimizer.zero_grad()
        with autocast():  # Mixed precision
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


# %%
# expects you already defined:
# - get_model(model_name, num_classes, pretrained=True)
# - train_one_epoch(...)
# - validate_model(...)
# - BoneTumorDataset(...)
# - train_transformations(...), test_transformations(...)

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

    # AUROC (val only; may be None)
    auroc = history["val_auroc"]
    if auroc and all(a is not None for a in auroc):
        ax4.plot(epochs, auroc, label="val")
    else:
        ax4.text(0.5, 0.5, "AUROC N/A", ha="center", va="center", transform=ax4.transAxes)
    ax4.set_title("AUROC"); ax4.set_xlabel("Epoch"); ax4.set_ylabel("AUROC"); ax4.legend()

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"📈 Saved curves to: {save_path}")
    if show:
        plt.show()
    return fig


# Map: model name -> weights enum (to get mean/std/size)
def get_weights_enum(model_name, pretrained=True):
    if not pretrained:
        return None
    mapping = {
        "ResNet152": models.ResNet152_Weights.DEFAULT,
        "efficientnet_v2_M": models.EfficientNet_V2_M_Weights.IMAGENET1K_V1,
        "efficientnet_v2_1": models.EfficientNet_V2_L_Weights.IMAGENET1K_V1,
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
    ):
    """
    Trains a single model by name with CE loss, AMP, AdamW,
    ReduceLROnPlateau (on val_acc), and Early Stopping (on val_acc).
    Saves best (by F1), best (by ACC), and last checkpoints under a per-model subfolder:
      <save_dir>/<sanitized_model_name>/
    Also prints per-class accuracies and overall precision/recall on save,
    and a final summary for the best-accuracy model.
    """
    import re

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    scaler = torch.amp.GradScaler('cuda')

    # -------- Build model
    model = get_model(model_name, num_classes=num_classes, pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )

    # -------- Pull mean/std/size from weights enum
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

    # -------- Build loaders if not provided
    if train_loader is None or val_loader is None:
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

        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory,
            persistent_workers=persistent_workers
        )
        val_loader = torch.utils.data.DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
            persistent_workers=persistent_workers
        )

    # -------- Save paths (per-model subfolder)
    _ensure_dir(save_dir)
    safe_name = re.sub(r'[^a-zA-Z0-9_\-]+', '_', str(model_name)).lower()
    if image_size_override is not None:
        safe_name = f"{safe_name}_image_size{image_size_override}"
    model_dir = os.path.join(save_dir, safe_name)
    _ensure_dir(model_dir)

    run_tag     = datetime.now().strftime("%Y%m%d_%H%M%S")
    best_f1_path= os.path.join(model_dir, f"{safe_name}_best_f1.pt")
    best_acc_path = os.path.join(model_dir, f"{safe_name}_best_acc.pt")
    last_path   = os.path.join(model_dir, f"{safe_name}_last.pt")
    history_path= os.path.join(model_dir, f"{safe_name}_history_{run_tag}.json")

    # -------- Train loop
    best_f1_for_ckpt = -float("inf")     # for saving "best" checkpoint (by F1)
    best_acc_for_ckpt= -float("inf")     # for saving "best" checkpoint (by ACC)
    best_acc_for_es  = -float("inf")     # for early stopping patience (by ACC)

    best_state_f1 = deepcopy(model.state_dict())
    best_state_acc= deepcopy(model.state_dict())
    epochs_no_improve = 0

    # track the best-accuracy model's metrics for final print
    best_acc_snapshot = None  # dict with acc, precision/recall, per-class acc, epoch

    history = {
        "epoch": [], "train_loss": [], "train_acc": [], "train_macro_f1": [],
        "val_loss": [], "val_acc": [], "val_macro_f1": [], "val_auroc": [], "lr": [],
        "norm_info": norm_info
    }

    # formatting helper
    def _fmt_list(xs, prec=3, max_items=20):
        xs = list(xs)
        if len(xs) > max_items:
            head = ", ".join(f"{v:.{prec}f}" for v in xs[:max_items])
            return f"[{head}, ...] (n={len(xs)})"
        return "[" + ", ".join(f"{v:.{prec}f}" for v in xs) + "]"

    for epoch in range(1, epochs + 1):
        print(f"\n===== Epoch {epoch}/{epochs} — {model_name} =====")

        train_loss, train_acc, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        val_metrics, _ = validate_model(
            model, val_loader, criterion, device, num_classes=num_classes
        )

        # scheduler on accuracy
        prev_lr = _current_lr(optimizer)
        scheduler.step(val_metrics["val_acc"])
        new_lr = _current_lr(optimizer)
        if new_lr is not None and prev_lr is not None and new_lr < prev_lr:
            print(f"🔻 ReduceLROnPlateau: LR reduced {prev_lr:.3e} → {new_lr:.3e}")
        curr_lr = new_lr

        print(
            f"Train: loss={train_loss:.4f} acc={train_acc:.4f} f1={train_f1:.4f} | "
            f"Val: loss={val_metrics['val_loss']:.4f} acc={val_metrics['val_acc']:.4f} "
            f"f1={val_metrics['val_macro_f1']:.4f} auroc={val_metrics['val_auroc'] if val_metrics['val_auroc'] is not None else 'n/a'} | "
            f"lr={curr_lr}"
        )

        # log
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["train_macro_f1"].append(train_f1)
        history["val_loss"].append(val_metrics["val_loss"])
        history["val_acc"].append(val_metrics["val_acc"])
        history["val_macro_f1"].append(val_metrics["val_macro_f1"])
        history["val_auroc"].append(val_metrics["val_auroc"])
        history["lr"].append(curr_lr)

        # alias for printing
        per_class_acc = val_metrics.get("val_acc_per_class") \
                        or val_metrics.get("val_recall_per_class")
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
                    "loss_name": "ce",
                    "norm_info": norm_info,
                    "epoch": epoch,
                    # metrics snapshot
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
                },
                best_f1_path,
            )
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
                    "loss_name": "ce",
                    "norm_info": norm_info,
                    "epoch": epoch,
                    # metrics snapshot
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
                },
                best_acc_path,
            )
            # NEW: mirror best-accuracy metrics into the history JSON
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
            }
            print("Saved BEST (by ACC). "
                  f"Per-class acc: {_fmt_list(per_class_acc)} | "
                  f"Overall P (micro/macro/weighted): "
                  f"{overall_p_micro:.3f}/{val_metrics['val_precision_macro']:.3f}/{val_metrics['val_precision_weighted']:.3f} | "
                  f"Overall R (micro/macro/weighted): "
                  f"{overall_r_micro:.3f}/{val_metrics['val_recall_macro']:.3f}/{val_metrics['val_recall_weighted']:.3f}")

        # ----- Early stopping on ACCURACY ONLY -----
        improved_acc_for_es = val_metrics["val_acc"] > (best_acc_for_es + es_min_delta)
        if improved_acc_for_es:
            best_acc_for_es = val_metrics["val_acc"]
            epochs_no_improve = 0
            # refresh snapshot for end-of-training print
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

        if early_stop and epochs_no_improve >= es_patience:
            print(f"Early stopping triggered (no ACC improvement ≥ {es_min_delta} for {es_patience} epochs).")
            break

        # always save last
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_name": model_name,
                "num_classes": num_classes,
                "pretrained": pretrained,
                "loss_name": "ce",
                "norm_info": norm_info,
                "epoch": epoch,
                # metrics snapshot for the LAST checkpoint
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
            },
            last_path,
        )
        print("Saved LAST. "
              f"Per-class acc: {_fmt_list(per_class_acc)} | "
              f"Overall P (micro/macro/weighted): "
              f"{overall_p_micro:.3f}/{val_metrics['val_precision_macro']:.3f}/{val_metrics['val_precision_weighted']:.3f} | "
              f"Overall R (micro/macro/weighted): "
              f"{overall_r_micro:.3f}/{val_metrics['val_recall_macro']:.3f}/{val_metrics['val_recall_weighted']:.3f}")

        # persist history JSON
        try:
            with open(history_path, "w") as f:
                json.dump(history, f, indent=2)
        except Exception as e:
            print(f"Warning: failed to write history JSON: {e}")

    # restore best weights
    if restore_best:
        model.load_state_dict(best_state_acc)

    # after training loop, before return
    curves_path = os.path.join(model_dir, f"{safe_name}_curves_{run_tag}.png")
    try:
        plot_history(history, save_path=curves_path, show=True)
    except Exception as e:
        print(f"Warning: failed to plot training curves: {e}")

    # final summary for the best-accuracy model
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

    return model, history, {
        "best": best_f1_path,        # best-by-F1 
        "best_acc": best_acc_path,   # best-by-accuracy
        "last": last_path,
        "history": history_path
    }



# %%
import time
time.sleep(100)

# %% [markdown]
# ResNet152: 0.8775

# %%
model, history, paths = train_model(
    model_name="ResNet152",
    num_classes=3,
    save_dir="./checkpoints_CLAHE",          # where to save best/last/history
    # Let train_model build the DataLoaders with correct mean/std/size:
    train_split_xlsx=TRAIN_SPLIT_XLSX,
    val_split_xlsx=TEST_SPLIT_XLSX,
    images_folder=IMAGES_FOLDER,
    annotations_folder=ANNOTATIONS_FOLDER,
    batch_size=16,
    use_clahe=True,
    #image_size_override=221,           
    # Training knobs (small numbers for a quick smoke test)
    epochs=150,                          # bump once you see it works
    lr=1e-4,
    weight_decay=1e-4,
    pretrained=True,
    early_stop=True,
    es_patience=10,                     # early stop if no F1 improvement
    device="cuda",
    print_norm_info=True,              # shows mean/std/size used
)

print("Saved files:", paths)
print("Last epoch macro-F1:", history["val_macro_f1"][-1])
print("Best epoch macro-F1:", max(history["val_macro_f1"]))
print("Best accuracy:", max(history["val_acc"]))

# %% [markdown]
# efficientnet_v2_M: 0.9095

# %%
model, history, paths = train_model(
    model_name="efficientnet_v2_M",
    num_classes=3,
    save_dir="./checkpoints_CLAHE",          # where to save best/last/history
    # Let train_model build the DataLoaders with correct mean/std/size:
    train_split_xlsx=TRAIN_SPLIT_XLSX,
    val_split_xlsx=TEST_SPLIT_XLSX,
    images_folder=IMAGES_FOLDER,
    annotations_folder=ANNOTATIONS_FOLDER,
    batch_size=16,
    use_clahe=True,
    #image_size_override=221,           
    # Training knobs (small numbers for a quick smoke test)
    epochs=150,                          # bump once you see it works
    lr=1e-4,
    weight_decay=1e-4,
    pretrained=True,
    early_stop=True,
    es_patience=10,                     # early stop if no F1 improvement
    device="cuda",
    print_norm_info=True,              # shows mean/std/size used
)

print("Saved files:", paths)
print("Last epoch macro-F1:", history["val_macro_f1"][-1])
print("Best epoch macro-F1:", max(history["val_macro_f1"]))
print("Best accuracy:", max(history["val_acc"]))

# %% [markdown]
# efficientnet_v2_1: 0.9174

# %%
model, history, paths = train_model(
    model_name="efficientnet_v2_1",
    num_classes=3,
    save_dir="./checkpoints_CLAHE",          # where to save best/last/history
    # Let train_model build the DataLoaders with correct mean/std/size:
    train_split_xlsx=TRAIN_SPLIT_XLSX,
    val_split_xlsx=TEST_SPLIT_XLSX,
    images_folder=IMAGES_FOLDER,
    annotations_folder=ANNOTATIONS_FOLDER,
    batch_size=16,
    use_clahe=True,
    #image_size_override=221,           
    # Training knobs (small numbers for a quick smoke test)
    epochs=150,                          # bump once you see it works
    lr=1e-4,
    weight_decay=1e-4,
    pretrained=True,
    early_stop=True,
    es_patience=10,                     # early stop if no F1 improvement
    device="cuda",
    print_norm_info=True,              # shows mean/std/size used
)

print("Saved files:", paths)
print("Last epoch macro-F1:", history["val_macro_f1"][-1])
print("Best epoch macro-F1:", max(history["val_macro_f1"]))
print("Best accuracy:", max(history["val_acc"]))

# %% [markdown]
# efficientnet_b5: 0.8988

# %%
model, history, paths = train_model(
    model_name="efficientnet_b5",
    num_classes=3,
    save_dir="./checkpoints_CLAHE",          # where to save best/last/history
    # Let train_model build the DataLoaders with correct mean/std/size:
    train_split_xlsx=TRAIN_SPLIT_XLSX,
    val_split_xlsx=TEST_SPLIT_XLSX,
    images_folder=IMAGES_FOLDER,
    annotations_folder=ANNOTATIONS_FOLDER,
    batch_size=16,
    use_clahe=True,
    #image_size_override=221,           
    # Training knobs (small numbers for a quick smoke test)
    epochs=150,                          # bump once you see it works
    lr=1e-4,
    weight_decay=1e-4,
    pretrained=True,
    early_stop=True,
    es_patience=10,                     # early stop if no F1 improvement
    device="cuda",
    print_norm_info=True,              # shows mean/std/size used
)

print("Saved files:", paths)
print("Last epoch macro-F1:", history["val_macro_f1"][-1])
print("Best epoch macro-F1:", max(history["val_macro_f1"]))
print("Best accuracy:", max(history["val_acc"]))

# %% [markdown]
# efficientnet_b6: 0.9081

# %%
model, history, paths = train_model(
    model_name="efficientnet_b6",
    num_classes=3,
    save_dir="./checkpoints_CLAHE",          # where to save best/last/history
    # Let train_model build the DataLoaders with correct mean/std/size:
    train_split_xlsx=TRAIN_SPLIT_XLSX,
    val_split_xlsx=TEST_SPLIT_XLSX,
    images_folder=IMAGES_FOLDER,
    annotations_folder=ANNOTATIONS_FOLDER,
    batch_size=16,
    use_clahe=True,
    image_size_override=512,           
    # Training knobs (small numbers for a quick smoke test)
    epochs=150,                          # bump once you see it works
    lr=1e-4,
    weight_decay=1e-4,
    pretrained=True,
    early_stop=True,
    es_patience=10,                     # early stop if no F1 improvement
    device="cuda",
    print_norm_info=True,              # shows mean/std/size used
)

print("Saved files:", paths)
print("Last epoch macro-F1:", history["val_macro_f1"][-1])
print("Best epoch macro-F1:", max(history["val_macro_f1"]))
print("Best accuracy:", max(history["val_acc"]))

# %% [markdown]
# b6 original image size

# %%
model, history, paths = train_model(
    model_name="efficientnet_b6",
    num_classes=3,
    save_dir="./checkpoints_CLAHE",          # where to save best/last/history
    # Let train_model build the DataLoaders with correct mean/std/size:
    train_split_xlsx=TRAIN_SPLIT_XLSX,
    val_split_xlsx=TEST_SPLIT_XLSX,
    images_folder=IMAGES_FOLDER,
    annotations_folder=ANNOTATIONS_FOLDER,
    batch_size=16,
    use_clahe=True,
    #image_size_override=512,           
    # Training knobs (small numbers for a quick smoke test)
    epochs=150,                          # bump once you see it works
    lr=1e-4,
    weight_decay=1e-4,
    pretrained=True,
    early_stop=True,
    es_patience=10,                     # early stop if no F1 improvement
    device="cuda",
    print_norm_info=True,              # shows mean/std/size used
)

print("Saved files:", paths)
print("Last epoch macro-F1:", history["val_macro_f1"][-1])
print("Best epoch macro-F1:", max(history["val_macro_f1"]))
print("Best accuracy:", max(history["val_acc"]))

# %% [markdown]
# efficientnet_b7: 0.9227

# %%
model, history, paths = train_model(
    model_name="efficientnet_b7",
    num_classes=3,
    save_dir="./checkpoints_CLAHE",          # where to save best/last/history
    # Let train_model build the DataLoaders with correct mean/std/size:
    train_split_xlsx=TRAIN_SPLIT_XLSX,
    val_split_xlsx=TEST_SPLIT_XLSX,
    images_folder=IMAGES_FOLDER,
    annotations_folder=ANNOTATIONS_FOLDER,
    batch_size=8,
    use_clahe=True,
    #image_size_override=608,           
    # Training knobs (small numbers for a quick smoke test)
    epochs=150,                          # bump once you see it works
    lr=1e-4,
    weight_decay=1e-4,
    pretrained=True,
    early_stop=True,
    es_patience=10,                     # early stop if no F1 improvement
    device="cuda",
    print_norm_info=True,              # shows mean/std/size used
)

print("Saved files:", paths)
print("Last epoch macro-F1:", history["val_macro_f1"][-1])
print("Best epoch macro-F1:", max(history["val_macro_f1"]))
print("Best accuracy:", max(history["val_acc"]))

# %% [markdown]
# efficientnet_b7_608

# %%
model, history, paths = train_model(
    model_name="efficientnet_b7",
    num_classes=3,
    save_dir="./checkpoints_CLAHE",          # where to save best/last/history
    # Let train_model build the DataLoaders with correct mean/std/size:
    train_split_xlsx=TRAIN_SPLIT_XLSX,
    val_split_xlsx=TEST_SPLIT_XLSX,
    images_folder=IMAGES_FOLDER,
    annotations_folder=ANNOTATIONS_FOLDER,
    batch_size=8,
    use_clahe=True,
    image_size_override=608,           
    # Training knobs (small numbers for a quick smoke test)
    epochs=150,                          # bump once you see it works
    lr=1e-4,
    weight_decay=1e-4,
    pretrained=True,
    early_stop=True,
    es_patience=10,                     # early stop if no F1 improvement
    device="cuda",
    print_norm_info=True,              # shows mean/std/size used
)

print("Saved files:", paths)
print("Last epoch macro-F1:", history["val_macro_f1"][-1])
print("Best epoch macro-F1:", max(history["val_macro_f1"]))
print("Best accuracy:", max(history["val_acc"]))

# %% [markdown]
# ConvNeXt_Large: 0.8895

# %%
model, history, paths = train_model(
    model_name="ConvNeXt_Large",
    num_classes=3,
    save_dir="./checkpoints_CLAHE",          # where to save best/last/history
    # Let train_model build the DataLoaders with correct mean/std/size:
    train_split_xlsx=TRAIN_SPLIT_XLSX,
    val_split_xlsx=TEST_SPLIT_XLSX,
    images_folder=IMAGES_FOLDER,
    annotations_folder=ANNOTATIONS_FOLDER,
    batch_size=16,
    use_clahe=True,
    #image_size_override=221,           
    # Training knobs (small numbers for a quick smoke test)
    epochs=150,                          # bump once you see it works
    lr=1e-4,
    weight_decay=1e-4,
    pretrained=True,
    early_stop=True,
    es_patience=10,                     # early stop if no F1 improvement
    device="cuda",
    print_norm_info=True,              # shows mean/std/size used
)

print("Saved files:", paths)
print("Last epoch macro-F1:", history["val_macro_f1"][-1])
print("Best epoch macro-F1:", max(history["val_macro_f1"]))
print("Best accuracy:", max(history["val_acc"]))

# %% [markdown]
# Swin_V2_B: 0.8549

# %%
model, history, paths = train_model(
    model_name="Swin_V2_B",
    num_classes=3,
    save_dir="./checkpoints_CLAHE",          # where to save best/last/history
    # Let train_model build the DataLoaders with correct mean/std/size:
    train_split_xlsx=TRAIN_SPLIT_XLSX,
    val_split_xlsx=TEST_SPLIT_XLSX,
    images_folder=IMAGES_FOLDER,
    annotations_folder=ANNOTATIONS_FOLDER,
    batch_size=16,
    use_clahe=True,
    #image_size_override=221,           
    # Training knobs (small numbers for a quick smoke test)
    epochs=150,                          # bump once you see it works
    lr=1e-4,
    weight_decay=1e-4,
    pretrained=True,
    early_stop=True,
    es_patience=10,                     # early stop if no F1 improvement
    device="cuda",
    print_norm_info=True,              # shows mean/std/size used
)

print("Saved files:", paths)
print("Last epoch macro-F1:", history["val_macro_f1"][-1])
print("Best epoch macro-F1:", max(history["val_macro_f1"]))
print("Best accuracy:", max(history["val_acc"]))

# %% [markdown]
# MaxVit_T: 0.8708

# %%
model, history, paths = train_model(
    model_name="MaxVit_T",
    num_classes=3,
    save_dir="./checkpoints_CLAHE",          # where to save best/last/history
    # Let train_model build the DataLoaders with correct mean/std/size:
    train_split_xlsx=TRAIN_SPLIT_XLSX,
    val_split_xlsx=TEST_SPLIT_XLSX,
    images_folder=IMAGES_FOLDER,
    annotations_folder=ANNOTATIONS_FOLDER,
    batch_size=16,
    use_clahe=True,
    #image_size_override=221,           
    # Training knobs (small numbers for a quick smoke test)
    epochs=150,                          # bump once you see it works
    lr=1e-4,
    weight_decay=1e-4,
    pretrained=True,
    early_stop=True,
    es_patience=10,                     # early stop if no F1 improvement
    device="cuda",
    print_norm_info=True,              # shows mean/std/size used
)

print("Saved files:", paths)
print("Last epoch macro-F1:", history["val_macro_f1"][-1])
print("Best epoch macro-F1:", max(history["val_macro_f1"]))
print("Best accuracy:", max(history["val_acc"]))

# %% [markdown]
# MobileNet_V3_Large: 0.8309

# %%
model, history, paths = train_model(
    model_name="MobileNet_V3_Large",
    num_classes=3,
    save_dir="./checkpoints_CLAHE",          # where to save best/last/history
    # Let train_model build the DataLoaders with correct mean/std/size:
    train_split_xlsx=TRAIN_SPLIT_XLSX,
    val_split_xlsx=TEST_SPLIT_XLSX,
    images_folder=IMAGES_FOLDER,
    annotations_folder=ANNOTATIONS_FOLDER,
    batch_size=16,
    use_clahe=True,
    #image_size_override=221,           
    # Training knobs (small numbers for a quick smoke test)
    epochs=150,                          # bump once you see it works
    lr=1e-4,
    weight_decay=1e-4,
    pretrained=True,
    early_stop=True,
    es_patience=10,                     # early stop if no F1 improvement
    device="cuda",
    print_norm_info=True,              # shows mean/std/size used
)

print("Saved files:", paths)
print("Last epoch macro-F1:", history["val_macro_f1"][-1])
print("Best epoch macro-F1:", max(history["val_macro_f1"]))
print("Best accuracy:", max(history["val_acc"]))