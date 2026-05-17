# %%
import torch, pprint
# ck_path = "/home/muhammad_jabbar/saad_data/Term 251/CAM/checkpoints/efficientnet_b6_best_f1.pt"
ck_path = "/home/muhammad_jabbar/saad_data/Term 251/CAM/checkpoints/efficientnet_b6/efficientnet_b6_best_f1.pt"

ck = torch.load(ck_path, map_location="cpu")
print("Top-level keys:", list(ck.keys()))

# Common things you might have:
for k in ("model_name","num_classes","pretrained","norm_info","metrics","val_history","train_history","epoch","best_f1","best_acc"):
    if k in ck:
        print(f"\n[{k}] =")
        pprint.pprint(ck[k])

# If metrics is nested (e.g., per-class), show a peek:
if "metrics" in ck and isinstance(ck["metrics"], dict):
    print("\nMetrics keys:", list(ck["metrics"].keys()))


# %%
# src/cam_simple.py
import os
import json
import math
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional, Set

from pytorch_grad_cam import HiResCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from quantus import PointingGame, AttributionLocalisation, RelevanceMassAccuracy

# ---- your modules (already in your repo)
from utils import get_model
from utils import BoneTumorDataset
from utils import test_transformations


# =========================
# Diagnostic / sanity checks
# =========================

def check_paths_readable(paths: List[str]) -> bool:
    ok = True
    for p in paths:
        if not os.path.exists(p):
            print(f"[ERROR] Path does not exist: {p}")
            ok = False
        elif not os.access(p, os.R_OK):
            print(f"[ERROR] Path is not readable: {p}")
            ok = False
    return ok


def _extract_image_from_sample(sample):
    if isinstance(sample, (tuple, list)):
        return sample[0]
    if isinstance(sample, dict):
        for k in ("image", "img", "x"):
            if k in sample:
                return sample[k]
        for v in sample.values():
            if torch.is_tensor(v):
                return v
    if torch.is_tensor(sample):
        return sample
    raise TypeError(f"Unsupported sample type for channel check: {type(sample)}")


def check_dataset_channels(dataset: BoneTumorDataset, num_samples: int = 10, expected_channels: int = 3):
    n = min(num_samples, len(dataset))
    for i in range(n):
        sample = dataset[i]
        img = _extract_image_from_sample(sample)
        if not torch.is_tensor(img):
            raise TypeError(f"Sample {i}: image is {type(img)}, expected torch.Tensor after transforms.")
        if img.ndim != 3:
            raise ValueError(f"Sample {i}: got shape {tuple(img.shape)}, expected [C,H,W].")
        c, h, w = img.shape
        if c != expected_channels:
            raise ValueError(f"Sample {i}: got {c} channels, expected {expected_channels}.")
        if not torch.is_floating_point(img):
            raise TypeError(f"Sample {i}: dtype {img.dtype}, expected floating point.")
    print(f"[OK] Checked {n} samples: all are float tensors with shape [{expected_channels}, H, W].")


def assert_masks_exist_for_tumors(dataset: BoneTumorDataset, annotations_folder: str):
    missing = []
    for img_path, label_id in dataset.data_list:
        if int(label_id) == 0:
            continue  # no_tumor can legitimately lack a mask
        stem = os.path.splitext(os.path.basename(img_path))[0]
        json_path = os.path.join(annotations_folder, f"{stem}.json")
        if not os.path.exists(json_path):
            missing.append(json_path)
    if missing:
        lines = "\n  ".join(os.path.basename(m) for m in missing[:20])
        raise FileNotFoundError(
            f"Found {len(missing)} tumor images without masks in {annotations_folder}. "
            f"Examples:\n  {lines}\n"
            "This violates the CAM evaluation assumption (tumor cases must have masks)."
        )
    print("[OK] All tumor-labeled samples have corresponding JSON masks.")


def dataset_info_brief(dataset: BoneTumorDataset, name: str = "Dataset"):
    from collections import Counter
    labels = [lid for _, lid in dataset.data_list]
    counts = Counter(labels)
    print(f"\n[INFO] {name}: {len(dataset)} images")
    for lid in sorted(counts):
        print(f"  label_id={lid}: {counts[lid]}")


def loader_info(loader, name: str = "Loader"):
    ds_len = len(loader.dataset)
    bs = loader.batch_size or 1
    print(f"\n[INFO] {name}: batches={math.ceil(ds_len/bs)}, batch_size={bs}")


def quick_folder_counts(images_folder: str, annotations_folder: str):
    img_exts = (".jpg", ".jpeg", ".png")
    n_imgs = len([f for f in os.listdir(images_folder) if f.lower().endswith(img_exts)])
    n_json = len([f for f in os.listdir(annotations_folder) if f.lower().endswith(".json")])
    print(f"[INFO] Images in {images_folder}: {n_imgs}")
    print(f"[INFO] JSON masks in {annotations_folder}: {n_json}")


# --- CSV selection helper: pick N per class with diversity and stratification ---
def _select_stems_from_csv(
    csv_path: str,
    n_per_class: int,
    *,
    model_name_filter: Optional[str] = None,
    tag_filter: Optional[str] = None,
    class_prob_cols: Dict[int, str] = None,
    id_col: str = "image_id",
    ytrue_col: str = "y_true",
    correct_col: str = "correct",
    tumor_name_col: str = "tumor_name",
    # diversity bins: near-threshold, mid, high
    quantiles: Tuple[float, float, float] = (0.15, 0.50, 0.85),
    per_tumor_cap: int = 4,  
) -> Set[str]:
    import numpy as _np
    df = pd.read_csv(csv_path)

    if class_prob_cols is None:
        class_prob_cols = {1: "p_benign", 2: "p_malignant"}

    # user filters
    if model_name_filter is not None and "model_name" in df.columns:
        df = df[df["model_name"] == model_name_filter]
    if tag_filter is not None and "tag" in df.columns:
        df = df[df["tag"] == tag_filter]

    # only misclassified tumors per CSV (failure cases)
    df = df[(df[ytrue_col].isin([1, 2])) & (df[correct_col] == 0)].copy()
    if df.empty:
        print("[WARN] CSV selection produced no rows after filtering.")
        return set()

    def pick_for_class(cls: int) -> List[str]:
        if cls not in class_prob_cols:
            return []
        col = class_prob_cols[cls]
        sub = df[df[ytrue_col] == cls].copy()
        if sub.empty:
            return []
        if col not in sub.columns:
            raise KeyError(f"Expected prob column '{col}' in CSV.")

        # compute bins by quantiles and pull roughly equal amounts from each
        q_low, q_mid, q_high = _np.quantile(sub[col].to_numpy(), quantiles)
        bins = {
            "near_threshold": sub[sub[col] <= q_low],
            "median": sub[(sub[col] > q_mid) & (sub[col] <= q_high)],
            "high": sub[sub[col] > q_high],
        }
        target_each = max(1, n_per_class // 3)
        selected_rows: List[Tuple[str, float]] = []

        def stratified_pick(block: pd.DataFrame, need: int) -> List[Tuple[str, float]]:
            if need <= 0 or block.empty:
                return []
            out: List[Tuple[str, float]] = []
            counts: Dict[str, int] = {}
            # sort for representativeness
            if block is bins["near_threshold"]:
                block = block.sort_values(col, ascending=True)
            elif block is bins["median"]:
                block = block.assign(_d=(block[col] - q_mid).abs()).sort_values("_d", ascending=True)
            else:
                block = block.sort_values(col, ascending=False)

            for _, r in block.iterrows():
                tn = str(r.get(tumor_name_col, "unknown"))
                c = counts.get(tn, 0)
                if c >= per_tumor_cap:
                    continue
                stem = os.path.splitext(os.path.basename(str(r[id_col])))[0]
                out.append((stem, float(r[col])))
                counts[tn] = c + 1
                if len(out) >= need:
                    break
            return out

        selected_rows += stratified_pick(bins["near_threshold"], target_each)
        selected_rows += stratified_pick(bins["median"], target_each)
        selected_rows += stratified_pick(bins["high"], n_per_class - len(selected_rows))

        if len(selected_rows) < n_per_class:
            already = {s for s, _ in selected_rows}
            rest = sub[
                ~sub[id_col].apply(lambda x: os.path.splitext(os.path.basename(str(x)))[0]).isin(already)
            ]
            extra = stratified_pick(rest, n_per_class - len(selected_rows))
            selected_rows += extra

        return [s for s, _ in selected_rows[:n_per_class]]

    stems = set(pick_for_class(1) + pick_for_class(2))
    return stems


# =========================
# Core CAM utilities
# =========================

def last_conv_layer(model: nn.Module) -> nn.Module:
    last = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise RuntimeError("No Conv2d found. Skip ViTs/MaxViT here or handle separately.")
    return last


def _pick_checkpoint_file(files: List[str]) -> str:
    for suffix in ("_best_f1.pt", "_best_acc.pt", "_last.pt"):
        cand = [f for f in files if f.endswith(suffix)]
        if cand:
            return cand[0]
    return ""


def load_ckpt_build_model(model_dir: str, device: torch.device) -> Tuple[nn.Module, Tuple[List[float], List[float], int], dict]:
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    files = os.listdir(model_dir)
    ck_name = _pick_checkpoint_file(files)
    if not ck_name:
        raise FileNotFoundError(f"No checkpoint in {model_dir}")

    ck_path = os.path.join(model_dir, ck_name)
    ck = torch.load(ck_path, map_location="cpu")

    model_name = ck.get("model_name")
    num_classes = ck.get("num_classes")
    if model_name is None or num_classes is None:
        raise KeyError(f"Checkpoint missing 'model_name' or 'num_classes': {ck_path}")

    model = get_model(model_name, num_classes=num_classes, pretrained=ck.get("pretrained", False)).to(device)
    state = ck.get("model_state_dict")
    if state is None:
        raise KeyError(f"Checkpoint missing 'model_state_dict': {ck_path}")
    model.load_state_dict(state, strict=True)
    model.eval()

    norm = ck.get("norm_info")
    if norm is None:
        print("[WARN] norm_info missing in checkpoint; falling back to ImageNet mean/std & 224.")
        norm = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "image_size": 224}

    mean = [float(x) for x in norm["mean"]]
    std  = [float(x) for x in norm["std"]]
    img_size = int(norm["image_size"])
    return model, (mean, std, img_size), ck


def load_mask_from_labelme(json_path: str, target_h: int, target_w: int,
                           shape_types=("polygon", "rectangle")) -> np.ndarray:
    mask = np.zeros((target_h, target_w), dtype=np.uint8)
    if not os.path.exists(json_path):
        print(f"[WARN] Missing JSON: {os.path.basename(json_path)}")
        return mask
    try:
        with open(json_path, "r") as f:
            data = json.load(f)

        H0, W0 = data.get("imageHeight"), data.get("imageWidth")
        if not (H0 and W0):
            print("[WARN] JSON missing imageWidth/imageHeight; assuming they equal target mask size.")
            H0, W0 = target_h, target_w

        for shp in data.get("shapes", []):
            st = (shp.get("shape_type") or "").lower()
            if st not in shape_types:
                continue
            pts = np.asarray(shp.get("points", []), dtype=np.float32)
            if st == "rectangle" and pts.shape == (2, 2):
                (x1, y1), (x2, y2) = pts
                pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
            if pts.ndim != 2 or pts.shape[0] < 3:
                continue
            pts[:, 0] *= (target_w / float(W0))
            pts[:, 1] *= (target_h / float(H0))
            cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
    except Exception as e:
        print(f"[WARN] Failed to parse/convert {os.path.basename(json_path)}: {e}")
        return np.zeros((target_h, target_w), dtype=np.uint8)
    return mask


def dilate_mask(m: np.ndarray, px: int = 5, *, kernel_shape: str = "square") -> np.ndarray:
    if px <= 0:
        return m.astype(np.uint8)
    if kernel_shape == "ellipse":
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    else:
        k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.dilate(m.astype(np.uint8), k, iterations=1)


def overlay_cam_gray(
    rgb01: np.ndarray,
    cam01: np.ndarray,
    *,
    alpha: float = 0.6,                 # max tint strength on high-CAM pixels
    threshold: float | None = 0.20,     # only tint where CAM >= threshold; set None to disable hard threshold
    colormap: int = cv2.COLORMAP_JET    # pick any OpenCV cmap
) -> np.ndarray:
    """
    Overlay a colored heatmap only where CAM is strong; keep background grayscale.
    rgb01: float HxWx3 in [0,1]
    cam01: float HxW (unnormalized OK)
    """
    cam = cam01.astype(np.float32)
    cmin, cmax = float(cam.min()), float(cam.max())
    if cmax > cmin:
        cam = (cam - cmin) / (cmax - cmin)
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    # Base grayscale image (kept unchanged where CAM is low)
    base_u8 = np.clip(rgb01 * 255.0, 0, 255).astype(np.uint8)
    gray_u8 = cv2.cvtColor(base_u8, cv2.COLOR_RGB2GRAY)
    gray3 = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB).astype(np.float32)

    # Color heatmap
    heat = cv2.applyColorMap(np.uint8(255 * cam), colormap)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32)

    # Per-pixel alpha from the CAM (optionally thresholded & re-scaled)
    if threshold is not None:
        # map [threshold,1] -> [0,1]
        w = (cam - threshold) / max(1e-6, 1.0 - threshold)
        w = np.clip(w, 0.0, 1.0)
    else:
        w = cam  # smooth weighting everywhere

    w = (alpha * w)[..., None]  # HxWx1

    # Blend only where w>0; elsewhere stays perfectly gray
    out = heat * w + gray3 * (1.0 - w)
    return np.clip(out, 0, 255).astype(np.uint8)



def build_cam_engine(model: nn.Module, method: str = "hirescam"):
    """
    method ∈ {'hirescam','gradcam++'}
    Pass eigen_smooth at call-time (compat across versions).
    """
    layer = last_conv_layer(model)
    m = method.lower().strip()
    if m == "hirescam":
        CAM = HiResCAM
    elif m in ("gradcam++", "grad-cam++", "grad_cam++"):
        CAM = GradCAMPlusPlus
    else:
        raise ValueError(f"Unsupported CAM method: {method}")
    return CAM(model=model, target_layers=[layer])  # device inferred from model


# ---------- core runner ----------
@torch.inference_mode()
def _predict(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model(x).argmax(1)


def run_cam_for_one_model(
    models_root: str,
    model_subdir: str,
    images_folder: str,
    annotations_folder: str,
    test_split_xlsx: str,
    batch_size: int = 16,
    method: str = "hirescam",
    out_dir: str = "outputs_smallpixel/cam",
    save_overlays: bool = True,
    max_overlays: int = 40,
    strict_masks: bool = True,
    verbose_checks: bool = False,
    cam_microbatch: int = 1,      # memory control: CAM computed in small chunks
    use_amp_for_cam: bool = True, # memory control: fp16 activations for CAM
    mask_dilate_pct: float = 0.006,
    # CHANGED: AttributionLocalisation now defaults to abs=False for the main report
    al_abs: bool = False,
    # NEW below:
    use_clahe_for_cam: Optional[bool] = None,
    overlay_show_mask: bool = True,
    overlay_mask_use_dilated: bool = True,
    overlay_mask_color: tuple = (0, 255, 0),  #
    overlay_mask_thickness: int = 2,          
    per_class_metrics: bool = True,
    only_correct: bool = False,
    mask_kernel_shape: str = "ellipse",  # "ellipse" or "square"
    selection_csv: Optional[str] = None,
    selection_n_per_class: int = 10,
    selection_filter_model: Optional[str] = None,  # optional: filter CSV rows by model_name
    selection_filter_tag: Optional[str] = None,    # optional: filter CSV rows by tag
) -> Dict:
    """
    Computes CAM metrics on tumor images (by default, correctly classified only).
    - Mask dilation uses a percentage of the image size for consistent tolerance across resolutions.
    - AttributionLocalisation is computed with positive_attributions=True and configurable abs (default False).
    - Also computes RelevanceMassAccuracy.
    """
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Basic path checks
    model_dir = os.path.join(models_root, model_subdir)
    paths_ok = check_paths_readable([models_root, model_dir, images_folder, annotations_folder, test_split_xlsx])
    if not paths_ok:
        raise FileNotFoundError("One or more required paths are missing / unreadable. See errors above.")

    if verbose_checks:
        quick_folder_counts(images_folder, annotations_folder)

    # ---- Load model & ckpt norm_info
    model, (mean, std, img_size), ck = load_ckpt_build_model(model_dir, device)

    if use_clahe_for_cam is None:
        use_clahe_for_cam = bool(ck.get("clahe_enabled", False))

    # ---- Data
    test_tfms = test_transformations(
        image_size=img_size,
        mean=tuple(mean),
        std=tuple(std),
        use_clahe=use_clahe_for_cam
    )

    ds = BoneTumorDataset(
        test_split_xlsx,
        images_folder,
        annotations_folder,
        transform=test_tfms,
        return_tumor_name=True,
    )
    if len(ds) == 0:
        raise RuntimeError("Test dataset is empty after building BoneTumorDataset.")

    assert_masks_exist_for_tumors(ds, annotations_folder)
    check_dataset_channels(ds, num_samples=min(10, len(ds)), expected_channels=3)

    # keep workers at 0 to be gentle on CPU/GPU memory overlap
    num_workers = 0
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    if verbose_checks:
        dataset_info_brief(ds, name=f"Test Set ({model_subdir})")
        loader_info(loader, name=f"Test Loader ({model_subdir})")

    # Optional: restrict to a paper-friendly subset from CSV with diversity + stratification
    selected_stems: Optional[Set[str]] = None
    if selection_csv:
        selected_stems = _select_stems_from_csv(
            selection_csv,
            n_per_class=int(selection_n_per_class),
            model_name_filter=selection_filter_model,
            tag_filter=selection_filter_tag,
        )
        # intersect with dataset stems to be safe
        if selected_stems:
            ds_stems = {os.path.splitext(os.path.basename(p))[0] for p, _ in ds.data_list}
            selected_stems = {s for s in selected_stems if s in ds_stems}
        if not selected_stems:
            print("[WARN] CSV selection empty after intersection; proceeding without selection.")
            selected_stems = None

    # ---- CAM engine
    cam_engine = build_cam_engine(model, method=method)

    cams_list, masks_list, y_list, ypred_list = [], [], [], []
    overlays_saved = 0
    global_idx = 0  # dataset offset across batches

    try:
        for batch in loader:
            x = batch[0].to(device, non_blocking=True)
            y = batch[1].to(device, non_blocking=True)

            preds = _predict(model, x)
            # FAILURE CASES: tumor samples that are misclassified
            keep = (y != 0) & (preds != y)

            if int(keep.sum().item()) == 0:
                global_idx += x.size(0)
                continue

            kept_positions = torch.nonzero(keep, as_tuple=False).squeeze(1).tolist()

            # If using CSV selection, keep only those stems
            if selected_stems is not None and kept_positions:
                filtered = []
                for pos_in_batch in kept_positions:
                    ds_idx = global_idx + int(pos_in_batch)
                    img_path, _lbl = ds.data_list[ds_idx]
                    stem = os.path.splitext(os.path.basename(img_path))[0]
                    if stem in selected_stems:
                        filtered.append(pos_in_batch)
                kept_positions = filtered

            if len(kept_positions) == 0:
                global_idx += x.size(0)
                continue

            # ---- CAM in micro-batches (lower peak memory)
            for start in range(0, len(kept_positions), max(1, int(cam_microbatch))):
                idxs = kept_positions[start:start + cam_microbatch]
                x_ch = x[idxs]
                y_ch = y[idxs]
                preds_ch = _predict(model, x_ch)
                targets = [ClassifierOutputTarget(int(c)) for c in preds_ch.tolist()]

                with torch.enable_grad():
                    if use_amp_for_cam and device.type == "cuda":
                        with torch.cuda.amp.autocast(dtype=torch.float16):
                            try:
                                cams_ch = cam_engine(input_tensor=x_ch, targets=targets, eigen_smooth=False)
                            except TypeError:
                                cams_ch = cam_engine(input_tensor=x_ch, targets=targets)
                    else:
                        try:
                            cams_ch = cam_engine(input_tensor=x_ch, targets=targets, eigen_smooth=False)
                        except TypeError:
                            cams_ch = cam_engine(input_tensor=x_ch, targets=targets)

                if cams_ch.ndim != 3:
                    raise RuntimeError(f"CAMs should be [B,H,W]; got shape {cams_ch.shape}.")

                H, W = cams_ch.shape[-2], cams_ch.shape[-1]

                # compute a per-image dilation radius from percentage of image size
                if mask_dilate_pct <= 0:
                    dil_px = 0
                else:
                    dil_px = max(1, int(round(mask_dilate_pct * max(H, W))))

                for j, pos_in_batch in enumerate(idxs):
                    ds_idx = global_idx + int(pos_in_batch)
                    img_path, _lbl = ds.data_list[ds_idx]
                    stem = os.path.splitext(os.path.basename(img_path))[0]
                    json_path = os.path.join(annotations_folder, f"{stem}.json")

                    m = load_mask_from_labelme(json_path, target_h=H, target_w=W, shape_types=("polygon",))
                    m_orig = m.copy()
                    m = dilate_mask(m, px=dil_px, kernel_shape=mask_kernel_shape)

                    if m.sum() == 0:
                        if strict_masks:
                            raise FileNotFoundError(f"Empty or missing mask for tumor image (after dilation): {json_path}")
                        else:
                            continue

                    cam_i = cams_ch[j]
                    cams_list.append(cam_i)
                    masks_list.append(m)
                    y_list.append(int(y_ch[j].item()))
                    ypred_list.append(int(preds_ch[j].item()))

                    if save_overlays and overlays_saved < max_overlays:
                        rgb = x_ch[j].detach().cpu().numpy().transpose(1, 2, 0)
                        rgb01 = np.clip((rgb * np.array(std, dtype=np.float32) + np.array(mean, dtype=np.float32)), 0.0, 1.0)
                        overlay = overlay_cam_gray(
                            rgb01, cam_i,
                            alpha=0.9,          # how strong the colors are on high CAM
                            threshold=0,     
                            colormap=cv2.COLORMAP_JET
                        )


                        if overlay_show_mask:
                            mask_for_draw = m if overlay_mask_use_dilated else m_orig
                            overlay = _overlay_mask_contours(
                                overlay.astype(np.uint8),
                                (mask_for_draw > 0).astype(np.uint8),
                                color=overlay_mask_color,                
                                thickness=overlay_mask_thickness          
                            )


                        odir = os.path.join(out_dir, "overlays", model_subdir)
                        os.makedirs(odir, exist_ok=True)
                        cv2.imwrite(
                            os.path.join(odir, f"{stem}_{method}.png"),
                            cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
                        )
                        overlays_saved += 1

                # free per-chunk tensors ASAP
                del x_ch, y_ch, cams_ch
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            global_idx += x.size(0)

    finally:
        try:
            if hasattr(cam_engine, "activations_and_grads") and hasattr(cam_engine.activations_and_grads, "release"):
                cam_engine.activations_and_grads.release()
        except Exception:
            pass

    if len(cams_list) == 0:
        print("[WARN] No eligible samples produced CAMs.")
        return {
            "model": model_subdir,
            "method": method,
            "n_cases": 0,
            "pointing_game_acc": float("nan"),
            "attr_localisation_mean": float("nan"),
            "attr_localisation_std": float("nan"),
            "relevance_mass_accuracy_mean": float("nan"),
            "relevance_mass_accuracy_std": float("nan"),
        }

    # ---- Quantus (CPU)
    A = np.stack(cams_list, axis=0)[:, None, ...].astype(np.float32)  # (N,1,H,W)
    print("Any negatives in CAMs?", np.any(A < 0))

    S = np.stack(masks_list, axis=0)[:, None, ...].astype(np.float32)  # (N,1,H,W)
    Y = np.array(y_list, dtype=np.int64)
    Ypred = np.array(ypred_list, dtype=np.int64)
    C_in = 3
    X = np.zeros((A.shape[0], C_in, A.shape[-2], A.shape[-1]), dtype=np.float32)

    def _compute_metrics(A_, S_, Y_, X_, model_, al_abs_):
        pg = PointingGame(return_aggregate=False, normalise=True)
        pg_scores = pg(model=model_, x_batch=X_, y_batch=Y_, a_batch=A_, s_batch=S_, channel_first=True)
        pg_acc_ = float(np.mean(pg_scores)) if len(pg_scores) > 0 else float("nan")

        al = AttributionLocalisation(positive_attributions=True, abs=bool(al_abs_), normalise=True, return_aggregate=False)
        al_scores = al(model=model_, x_batch=X_, y_batch=Y_, a_batch=A_, s_batch=S_, channel_first=True)
        al_mean_ = float(np.mean(al_scores)) if len(al_scores) > 0 else float("nan")
        al_std_  = float(np.std(al_scores)) if len(al_scores) > 0 else float("nan")

        rma = RelevanceMassAccuracy(return_aggregate=False, normalise=True)
        rma_scores = rma(model=model_, x_batch=X_, y_batch=Y_, a_batch=A_, s_batch=S_, channel_first=True)
        rma_mean_ = float(np.mean(rma_scores)) if len(rma_scores) > 0 else float("nan")
        rma_std_  = float(np.std(rma_scores)) if len(rma_scores) > 0 else float("nan")

        return dict(pg=pg_acc_, al_mean=al_mean_, al_std=al_std_, rma_mean=rma_mean_, rma_std=rma_std_)

    # combined
    combined = _compute_metrics(A, S, Ypred, X, model, al_abs)

    # per-class (1=benign, 2=malignant)
    result = {
        "model": model_subdir,
        "method": method,
        "n_cases": int(A.shape[0]),
        "pointing_game_acc": combined["pg"],
        "attr_localisation_mean": combined["al_mean"],
        "attr_localisation_std": combined["al_std"],
        "relevance_mass_accuracy_mean": combined["rma_mean"],
        "relevance_mass_accuracy_std": combined["rma_std"],
        "n_pred_benign": int(np.sum(Ypred == 1)),
        "n_pred_malignant": int(np.sum(Ypred == 2)),
    }

    if per_class_metrics:
        out: Dict[str, float] = {}

        # Failure mode 1: true benign (1) predicted malignant (2)
        idx = np.where((Y == 1) & (Ypred == 2))[0]
        out["n_cases_benign_to_malignant"] = int(idx.size)
        if idx.size > 0:
            mtr = _compute_metrics(A[idx], S[idx], Ypred[idx], X[idx], model, al_abs)
            out.update({
                "pointing_game_acc_benign_to_malignant": mtr["pg"],
                "attr_localisation_mean_benign_to_malignant": mtr["al_mean"],
                "attr_localisation_std_benign_to_malignant": mtr["al_std"],
                "relevance_mass_accuracy_mean_benign_to_malignant": mtr["rma_mean"],
                "relevance_mass_accuracy_std_benign_to_malignant": mtr["rma_std"],
            })
        else:
            out.update({
                "pointing_game_acc_benign_to_malignant": float("nan"),
                "attr_localisation_mean_benign_to_malignant": float("nan"),
                "attr_localisation_std_benign_to_malignant": float("nan"),
                "relevance_mass_accuracy_mean_benign_to_malignant": float("nan"),
                "relevance_mass_accuracy_std_benign_to_malignant": float("nan"),
            })

        # Failure mode 2: true malignant (2) predicted benign (1)
        idx = np.where((Y == 2) & (Ypred == 1))[0]
        out["n_cases_malignant_to_benign"] = int(idx.size)
        if idx.size > 0:
            mtr = _compute_metrics(A[idx], S[idx], Ypred[idx], X[idx], model, al_abs)
            out.update({
                "pointing_game_acc_malignant_to_benign": mtr["pg"],
                "attr_localisation_mean_malignant_to_benign": mtr["al_mean"],
                "attr_localisation_std_malignant_to_benign": mtr["al_std"],
                "relevance_mass_accuracy_mean_malignant_to_benign": mtr["rma_mean"],
                "relevance_mass_accuracy_std_malignant_to_benign": mtr["rma_std"],
            })
        else:
            out.update({
                "pointing_game_acc_malignant_to_benign": float("nan"),
                "attr_localisation_mean_malignant_to_benign": float("nan"),
                "attr_localisation_std_malignant_to_benign": float("nan"),
                "relevance_mass_accuracy_mean_malignant_to_benign": float("nan"),
                "relevance_mass_accuracy_std_malignant_to_benign": float("nan"),
            })

        result.update(out)


    return result


def run_cam_for_models(
    models_root: str,
    model_subdirs: List[str],
    images_folder: str,
    annotations_folder: str,
    test_split_xlsx: str,
    method: str = "hirescam",
    batch_size: int = 16,
    out_dir: str = "outputs_smallpixel/cam",
    strict_masks: bool = True,
    verbose_checks: bool = False,
    cam_microbatch: int = 1,
    use_amp_for_cam: bool = True,
    # CHANGED: percentage dilation instead of fixed pixels
    mask_dilate_pct: float = 0.03,
    # CHANGED: default abs=False for the main report
    al_abs: bool = False,
    # NEW pass-throughs:
    use_clahe_for_cam: Optional[bool] = None,
    overlay_show_mask: bool = True,
    overlay_mask_use_dilated: bool = True,
    overlay_mask_color: tuple = (0, 255, 0),  
    overlay_mask_thickness: int = 2,          
    per_class_metrics: bool = True,
    only_correct: bool = False,
    mask_kernel_shape: str = "ellipse",
    selection_csv: Optional[str] = None,
    selection_n_per_class: int = 10,
    selection_filter_model: Optional[str] = None,
    selection_filter_tag: Optional[str] = None,
):
    rows = []
    for m in model_subdirs:
        res = run_cam_for_one_model(
            models_root=models_root,
            model_subdir=m,
            images_folder=images_folder,
            annotations_folder=annotations_folder,
            test_split_xlsx=test_split_xlsx,
            batch_size=batch_size,
            method=method,
            out_dir=out_dir,
            strict_masks=strict_masks,
            verbose_checks=verbose_checks,
            cam_microbatch=cam_microbatch,
            use_amp_for_cam=use_amp_for_cam,
            mask_dilate_pct=mask_dilate_pct,
            al_abs=al_abs,
            # new:
            use_clahe_for_cam=use_clahe_for_cam,
            overlay_show_mask=overlay_show_mask,
            overlay_mask_use_dilated=overlay_mask_use_dilated,
            overlay_mask_color=overlay_mask_color,           
            overlay_mask_thickness=overlay_mask_thickness,
            per_class_metrics=per_class_metrics,
            only_correct=only_correct,
            mask_kernel_shape=mask_kernel_shape,
            selection_csv=selection_csv,
            selection_n_per_class=selection_n_per_class,
            selection_filter_model=selection_filter_model,
            selection_filter_tag=selection_filter_tag,
        )
        rows.append(res)

    cols = [
        "model", "method", "n_cases",
        "pointing_game_acc",
        "attr_localisation_mean", "attr_localisation_std",
        "relevance_mass_accuracy_mean", "relevance_mass_accuracy_std",
        "n_pred_benign", "n_pred_malignant",   
    ]
    if per_class_metrics:
        cols += [
            "n_cases_benign_to_malignant",
            "pointing_game_acc_benign_to_malignant",
            "attr_localisation_mean_benign_to_malignant",
            "attr_localisation_std_benign_to_malignant",
            "relevance_mass_accuracy_mean_benign_to_malignant",
            "relevance_mass_accuracy_std_benign_to_malignant",

            "n_cases_malignant_to_benign",
            "pointing_game_acc_malignant_to_benign",
            "attr_localisation_mean_malignant_to_benign",
            "attr_localisation_std_malignant_to_benign",
            "relevance_mass_accuracy_mean_malignant_to_benign",
            "relevance_mass_accuracy_std_malignant_to_benign",
        ]

    df = pd.DataFrame(rows, columns=cols)

    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, f"cam_metrics_{method}.csv"), index=False)
    return df


# =========================
# Preview: JSON mask alignment before/after transforms
# =========================
def _draw_labelme_shapes_on_image(rgb: np.ndarray, json_path: str,
                                  polygons_color=(0, 255, 0), rects_color=(255, 0, 0),
                                  thickness: int = 2) -> np.ndarray:
    """
    Draw LabelMe polygons (green) and rectangles (red) onto a copy of the input RGB image.
    """
    vis = rgb.copy()
    if not os.path.exists(json_path):
        cv2.putText(vis, "JSON MISSING", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2, cv2.LINE_AA)
        return vis

    try:
        with open(json_path, "r") as f:
            data = json.load(f)
        H0, W0 = data.get("imageHeight"), data.get("imageWidth")
        if not (H0 and W0):
            H0, W0 = rgb.shape[:2]

        for shp in data.get("shapes", []):
            st = (shp.get("shape_type") or "").lower()
            pts = np.asarray(shp.get("points", []), dtype=np.float32)

            if st == "rectangle" and pts.shape == (2, 2):
                (x1, y1), (x2, y2) = pts
                pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)

            if pts.ndim != 2 or pts.shape[0] < 3:
                continue

            # LabelMe points are already in the original image coordinate system
            pts_i = pts.astype(np.int32)
            if st == "rectangle":
                cv2.polylines(vis, [pts_i], isClosed=True, color=rects_color, thickness=thickness)
            else:
                cv2.polylines(vis, [pts_i], isClosed=True, color=polygons_color, thickness=thickness)

    except Exception as e:
        cv2.putText(vis, f"JSON PARSE ERROR: {e}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2, cv2.LINE_AA)

    return vis


def _denorm_tensor_to_uint8_rgb(x: torch.Tensor, mean, std) -> np.ndarray:
    """
    x: CHW torch tensor after Normalize; returns HxWx3 uint8 RGB
    """
    x = x.detach().cpu().float().numpy().transpose(1, 2, 0)
    x = x * np.array(std, dtype=np.float32) + np.array(mean, dtype=np.float32)
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0 + 0.5).astype(np.uint8)


def _overlay_mask_contours(rgb: np.ndarray, mask01: np.ndarray, color=(0, 255, 0), thickness=2) -> np.ndarray:
    """
    Draw mask contours on rgb; mask01 is 0/1 or 0..255 uint8
    """
    vis = rgb.copy()
    m = (mask01 > 0).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, color, thickness)
    return vis


def preview_labelme_alignment(
    models_root: str,
    model_subdir: str,
    images_folder: str,
    annotations_folder: str,
    test_split_xlsx: str,
    stems: Optional[List[str]] = None,  # basenames without extension; if None, sample from dataset
    n: int = 4,
    shape_types=("polygon", "rectangle"),
    dilate_px: int = 0,
    seed: int = 0,
    save_dir: Optional[str] = None,
):
    """
    Show side-by-side:
      (left)  original image with LabelMe shapes
      (right) transformed image with scaled mask contours (using the same norm/size as the ckpt)
    Notes:
      - Post-transform mask is built via load_mask_from_labelme(..., target_h, target_w) so it will align
        with the *resized* test image. If your test transform does letterboxing/cropping, this preview helps reveal that.
    """
    import random
    import matplotlib.pyplot as plt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _model, (mean, std, img_size), _ = load_ckpt_build_model(os.path.join(models_root, model_subdir), device)
    tfm = test_transformations(image_size=img_size, mean=tuple(mean), std=tuple(std))

    # Build dataset to (a) reuse its filename list and (b) pick tumor cases if sampling.
    ds = BoneTumorDataset(
        test_split_xlsx, images_folder, annotations_folder,
        transform=tfm, return_tumor_name=True
    )

    # Map stems to full image paths from dataset to be robust to extensions (.jpeg/.jpg/.png)
    stem_to_path: Dict[str, str] = {}
    tumor_stems: List[str] = []
    for path, label_id in ds.data_list:
        stem = os.path.splitext(os.path.basename(path))[0]
        stem_to_path[stem] = path
        if int(label_id) != 0:
            tumor_stems.append(stem)

    # Choose which items to visualize
    if stems is None:
        random.seed(seed)
        pool = tumor_stems if len(tumor_stems) > 0 else list(stem_to_path.keys())
        stems = random.sample(pool, k=min(n, len(pool)))
    else:
        stems = stems[:n]

    cols = 2
    rows = len(stems)
    fig, axes = plt.subplots(rows, cols, figsize=(10, 4 * rows))
    if rows == 1:
        axes = np.array([axes])  # unify shape

    for r, stem in enumerate(stems):
        # ---------- Load original image ----------
        img_path = stem_to_path.get(stem, None)
        if img_path is None:
            print(f"[WARN] Could not find image for stem '{stem}' in dataset; skipping.")
            continue

        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"[WARN] Failed to read image: {img_path}; skipping.")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        json_path = os.path.join(annotations_folder, f"{stem}.json")

        # ---------- Original with shapes ----------
        vis_left = _draw_labelme_shapes_on_image(rgb, json_path)

        # ---------- Transformed image (denormalised for display) ----------
        # Try to run the *image* through your test transformations:
        t_out = None
        try:
            t_out = tfm(image=rgb)  # Albumentations dict
            x_t = t_out["image"] if isinstance(t_out, dict) else t_out
        except Exception:
            try:
                from PIL import Image
                x_t = tfm(Image.fromarray(rgb))
            except Exception:
                x_t = torch.from_numpy(cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)).permute(2, 0, 1).float() / 255.0

        if not torch.is_tensor(x_t):
            if isinstance(x_t, np.ndarray):
                x_t = torch.from_numpy(x_t).permute(2, 0, 1).float()
                if x_t.max() > 1.5:
                    x_t = x_t / 255.0
            else:
                raise TypeError(f"Unexpected transformed image type: {type(x_t)}")

        vis_right = _denorm_tensor_to_uint8_rgb(x_t, mean, std)
        Ht, Wt = vis_right.shape[:2]

        # ---------- Scaled mask & contours on the transformed image ----------
        m = load_mask_from_labelme(json_path, target_h=Ht, target_w=Wt, shape_types=shape_types)
        if dilate_px > 0:
            m = dilate_mask(m, px=int(dilate_px))
        vis_right = _overlay_mask_contours(vis_right, m, color=(0, 255, 0), thickness=2)

        # ---------- Plot ----------
        axL, axR = axes[r, 0], axes[r, 1]
        axL.imshow(vis_left); axL.set_title(f"{stem}  (original + LabelMe shapes)"); axL.axis("off")
        axR.imshow(vis_right); axR.set_title(f"{stem}  (post-transform + scaled mask)"); axR.axis("off")

        # Optionally save panels
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, f"{stem}_orig_shapes.png"),
                        cv2.cvtColor(vis_left, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(save_dir, f"{stem}_post_transform_mask.png"),
                        cv2.cvtColor(vis_right, cv2.COLOR_RGB2BGR))

    plt.tight_layout()
    plt.show()


# ---------- Example usage (HiResCAM only) ----------
if __name__ == "__main__":
    models_root = "/home/muhammad_jabbar/saad_data/Term 251/CAM/checkpoints"
    images      = "/home/muhammad_jabbar/saad_data/BTXRD_extracted/BTXRD/images"
    ann         = "/home/muhammad_jabbar/saad_data/BTXRD_extracted/BTXRD/Annotations"
    test_xlsx   = "/home/muhammad_jabbar/saad_data/val.xlsx"

    df_hi = run_cam_for_models(
        models_root=models_root,
        model_subdirs=["efficientnet_b6"],
        images_folder=images,
        annotations_folder=ann,
        test_split_xlsx=test_xlsx,
        method="hirescam",
        batch_size=12,
        out_dir="outputs_smallpixel/cam_failures",
        strict_masks=True,
        verbose_checks=True,
        cam_microbatch=1,
        use_amp_for_cam=True,
        mask_dilate_pct=0.05,
        al_abs=True,

        use_clahe_for_cam=True,
        mask_kernel_shape="ellipse",
        overlay_show_mask=True,
        overlay_mask_use_dilated=True,
        overlay_mask_color=(0, 0, 100),
        overlay_mask_thickness=2,
        per_class_metrics=True,

        # sample failure cases from the same preds CSV
        selection_csv="/home/muhammad_jabbar/saad_data/Term 251/Experiments/PhaseB/Phase_B_Classification_Ablation_Results/Full_Dev_Run/_full_dev/test_eval/efficientnet_b6_test_final_seed96_preds.csv",
        selection_n_per_class=20,
    )
    print(df_hi)



# %%
import os
import cv2
import math
import pandas as pd
import matplotlib.pyplot as plt

_ID_TO_CLASS = {0: "no_tumor", 1: "benign", 2: "malignant"}

def _stem_from_overlay_name(fname: str) -> str:
    """Return IMG stem from a saved overlay filename like 'IMG000024_hirescam_xxx.png' → 'IMG000024'."""
    base = os.path.splitext(os.path.basename(fname))[0]
    return base.split("_", 1)[0]  # before first underscore

def _class_from_csv_stem(csv_df: pd.DataFrame, stem: str, *, use_col: str = "y_true") -> str:
    """
    Find class name for an image stem using the CSV.
    CSV has 'image_id' like 'IMG000024.jpeg'; we compare stems and pull y_true or y_pred.
    """
    # build (once per call) a mapping stem → row, to handle large CSVs efficiently
    # (cache it inside df to avoid rebuilding if called repeatedly)
    if not hasattr(csv_df, "_stem_index"):
        tmp = csv_df.copy()
        tmp["_stem"] = tmp["image_id"].astype(str).apply(lambda x: os.path.splitext(os.path.basename(x))[0])
        csv_df._stem_index = tmp.set_index("_stem")  # type: ignore[attr-defined]

    row = None
    if stem in csv_df._stem_index.index:  # type: ignore[attr-defined]
        row = csv_df._stem_index.loc[stem]  # could be Series or DataFrame if duplicates
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

    if row is None or use_col not in row:
        return "unknown"

    cls_id = int(row[use_col])
    return _ID_TO_CLASS.get(cls_id, f"class_{cls_id}").upper()


def _pretty_class_from_id(cls_id: int) -> str:
    """0/1/2 → 'No Tumor' / 'Benign' / 'Malignant'."""
    raw = _ID_TO_CLASS.get(int(cls_id), f"class_{cls_id}")
    return raw.replace("_", " ").title()

def _pretty_tumor_name(raw: str | float | None) -> str | None:
    """
    Make a nicer tumor_name:
    - None / NaN / 'no_tumor' → None
    - 'osteosarcoma' → 'Osteosarcoma'
    - 'other mt' → 'Other Mt' (kept simple—can expand later if you want)
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() == "no_tumor":
        return None
    return s.replace("_", " ").title()

def _title_from_csv_stem(csv_df: pd.DataFrame, stem: str, *, use_col: str = "y_true",
                         title_prefix: str = "") -> str:
    """
    Build 'TumorName — Class' or just 'No Tumor' if class==0 or tumor_name missing.
    Caches a stem index on the DataFrame for speed.
    """
    # cache stem index once
    if not hasattr(csv_df, "_stem_index"):
        tmp = csv_df.copy()
        tmp["_stem"] = tmp["image_id"].astype(str).apply(
            lambda x: os.path.splitext(os.path.basename(x))[0]
        )
        csv_df._stem_index = tmp.set_index("_stem")  # type: ignore[attr-defined]

    row = None
    idx = getattr(csv_df, "_stem_index").index  # type: ignore[attr-defined]
    if stem in idx:
        row = getattr(csv_df, "_stem_index").loc[stem]  # type: ignore[attr-defined]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

    # fallbacks
    if row is None:
        return f"{title_prefix}Unknown"

    cls_name = _pretty_class_from_id(row.get(use_col, 0))
    tumor_nice = _pretty_tumor_name(row.get("tumor_name", None))

    if cls_name == "No Tumor" or tumor_nice is None:
        return f"{title_prefix}{cls_name}"
    # TumorName — Class
    return f"{title_prefix}{tumor_nice} - {cls_name}"


def make_cam_grid(
    cam_images: list[str] | str,
    csv_path: str,
    out_path: str,
    *,
    ncols: int = 2,
    title_from: str = "y_true",        # "y_true" (default) or "y_pred"
    title_prefix: str = "",            # e.g., "True: " or "Pred: "
    figure_dpi: int = 400,
    figsize_per_cell: tuple[float, float] = (4.0, 4.0),  # width, height per subplot
    tight_layout: bool = True
) -> str:
    """
    Build a 2 x (N/2) grid from CAM overlay PNGs and label each with the class from CSV.
    - cam_images: list of filepaths OR a directory containing the overlay PNGs.
    - csv_path: path to your predictions CSV (with columns 'image_id', 'y_true', 'y_pred', ...).
    - out_path: where to save the resulting panel PNG.
    Returns out_path.
    """
    # Collect images
    if isinstance(cam_images, str):
        # treat as directory; take all PNGs
        all_pngs = [os.path.join(cam_images, f) for f in os.listdir(cam_images) if f.lower().endswith(".png")]
        cam_list = sorted(all_pngs)
    else:
        cam_list = list(cam_images)

    if len(cam_list) < 2 or len(cam_list) % 2 != 0:
        # enforce multiple of 2; drop the last if odd
        cam_list = cam_list[:len(cam_list) - (len(cam_list) % 2)]
        if len(cam_list) < 2:
            raise ValueError("Need at least 2 CAM images (and a multiple of 2).")

    # Read CSV (once)
    df = pd.read_csv(csv_path)

    n = len(cam_list)
    nrows = n // ncols
    fig_w = figsize_per_cell[0] * ncols
    fig_h = figsize_per_cell[1] * nrows

    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), dpi=figure_dpi)
    if nrows == 1:
        axes = axes.reshape(1, -1)  # always 2D for indexing

    k = 0
    for r in range(nrows):
        for c in range(ncols):
            ax = axes[r, c]
            path = cam_list[k]
            k += 1

            # load overlay (BGR→RGB)
            bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            if bgr is None:
                ax.axis("off")
                ax.set_title(f"[missing]\n{os.path.basename(path)}", fontsize=10)
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            stem = _stem_from_overlay_name(path)
            title = _title_from_csv_stem(df, stem, use_col=title_from, title_prefix=title_prefix)

            ax.imshow(rgb)
            ax.set_title(title, fontsize=14, pad=6)
            ax.axis("off")

    if tight_layout:
        plt.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# %%
panel_path = make_cam_grid(
    cam_images="/home/muhammad_jabbar/saad_data/Term 251/CAM/outputs_smallpixel/cam_failures/overlays/efficientnet_b6",
    csv_path="/home/muhammad_jabbar/saad_data/Term 251/Experiments/PhaseB/Phase_B_Classification_Ablation_Results/Full_Dev_Run/_full_dev/test_eval/efficientnet_b6_test_final_seed96_preds.csv",
    out_path="/home/muhammad_jabbar/saad_data/Term 251/CAM/outputs_smallpixel/cam_failures/panels/failures_pred.png",
    ncols=3,
    title_from="y_pred",
    title_prefix="Pred: ",
)
print("Saved panel:", panel_path)


# %%
import os
import pandas as pd

in_csv = "/home/muhammad_jabbar/saad_data/Term 251/CAM/outputs_smallpixel/cam_failures/cam_metrics_hirescam.csv"

df = pd.read_csv(in_csv)

# -------- Overall table --------
overall_cols = {
    "model": "Model",
    "method": "Method",
    "n_cases": "N",
    "pointing_game_acc": "PG",
    "attr_localisation_mean": "AL",
    "relevance_mass_accuracy_mean": "RMA",
}
overall = (
    df[list(overall_cols.keys())]
    .rename(columns=overall_cols)
    .copy()
)
# optional: pretty rounding
for c in ["PG", "AL", "RMA"]:
    overall[c] = overall[c].astype(float).round(3)

# -------- Per-class table --------
rows = []
for _, r in df.iterrows():
    for cls in ["benign", "malignant"]:
        rows.append({
            "Model": r["model"],
            "Method": r["method"],
            "Class": cls.capitalize(),
            "N": int(r.get(f"n_cases_{cls}", 0)),
            "PG": float(r.get(f"pointing_game_acc_{cls}", float("nan"))),
            "AL": float(r.get(f"attr_localisation_mean_{cls}", float("nan"))),
            "RMA": float(r.get(f"relevance_mass_accuracy_mean_{cls}", float("nan"))),
        })
per_class = pd.DataFrame(rows)
for c in ["PG", "AL", "RMA"]:
    per_class[c] = per_class[c].round(3)

# -------- Save next to input --------
out_dir = os.path.dirname(in_csv) or "."
overall_out = os.path.join(out_dir, "cam_metrics_overall_table.csv")
perclass_out = os.path.join(out_dir, "cam_metrics_perclass_table.csv")
overall.to_csv(overall_out, index=False)
per_class.to_csv(perclass_out, index=False)

print("Overall table:")
print(overall.to_string(index=False))
print("\nPer-class table:")
print(per_class.to_string(index=False))
print(f"\nSaved:\n- {overall_out}\n- {perclass_out}")



