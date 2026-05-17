# %%
#!/usr/bin/env python3
"""
Simplified extractor: edit ROOTS below to your two folders.
Outputs go to OUTDIR with both CSV and Parquet by default.
"""

import json
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd


# ======= EDIT THESE =======
ROOTS = [
    "/home/muhammad_jabbar/saad_data/Term 251/Classification and Results/checkpoints",
    "/home/muhammad_jabbar/saad_data/Term 251/Classification and Results/checkpoints_CLAHE",
]
OUTDIR = "."
WRITE_FORMAT = "csv"  
# ==========================


HISTORY_GLOB = "*_history_*.json"
TIMESTAMP_RE = re.compile(r"(\d{8})_(\d{6})")  # YYYYMMDD_HHMMSS
IMAGE_SIZE_IN_DIR_RE = re.compile(r"image_size(\d+)", re.IGNORECASE)


def parse_timestamp_from_filename(path: Path) -> Optional[datetime]:
    m = TIMESTAMP_RE.search(path.name)
    if not m:
        return None
    date_part, time_part = m.groups()
    try:
        return datetime.strptime(date_part + time_part, "%Y%m%d%H%M%S")
    except ValueError:
        return None


def find_latest_history_file(model_dir: Path) -> Optional[Path]:
    candidates = list(model_dir.glob(HISTORY_GLOB))
    if not candidates:
        return None

    def key_fn(p: Path):
        ts = parse_timestamp_from_filename(p)
        return (ts or datetime.fromtimestamp(p.stat().st_mtime))

    return max(candidates, key=key_fn)


def best_idx(values: List[Optional[float]], mode: str = "max") -> Optional[int]:
    filtered = [(i, v) for i, v in enumerate(values) if v is not None]
    if not filtered:
        return None
    if mode == "max":
        return max(filtered, key=lambda x: x[1])[0]
    else:
        return min(filtered, key=lambda x: x[1])[0]


def to_float_list(xs) -> List[Optional[float]]:
    if xs is None:
        return []
    out = []
    for v in xs:
        try:
            out.append(float(v) if v is not None else None)
        except Exception:
            out.append(None)
    return out


def parse_model_dir_name(name: str):
    m = IMAGE_SIZE_IN_DIR_RE.search(name)
    if m:
        try:
            size = int(m.group(1))
        except ValueError:
            size = None
        base = IMAGE_SIZE_IN_DIR_RE.sub("", name).rstrip("_-")
        return base, size
    return name, None


def summarize_run(root: Path, model_dir: Path, clahe_flag: bool):
    hist_path = find_latest_history_file(model_dir)
    if hist_path is None:
        return None

    try:
        with open(hist_path, "r") as f:
            hist = json.load(f)
    except Exception as e:
        return {
            "error": f"Failed to load {hist_path}: {e}",
            "root": str(root),
            "clahe": clahe_flag,
            "model_dir": model_dir.name,
            "history_file": str(hist_path)
        }

    epoch = hist.get("epoch", [])
    train_loss = to_float_list(hist.get("train_loss", []))
    train_acc = to_float_list(hist.get("train_acc", []))
    train_macro_f1 = to_float_list(hist.get("train_macro_f1", []))
    val_loss = to_float_list(hist.get("val_loss", []))
    val_acc = to_float_list(hist.get("val_acc", []))
    val_macro_f1 = to_float_list(hist.get("val_macro_f1", []))
    val_auroc = to_float_list(hist.get("val_auroc", []))
    lr_list = to_float_list(hist.get("lr", []))

    norm_info = hist.get("norm_info", {}) or {}
    norm_mean = norm_info.get("mean")
    norm_std = norm_info.get("std")
    norm_image_size = norm_info.get("image_size")

    base_model_name, image_size_from_dir = parse_model_dir_name(model_dir.name)

    idx_best_acc = best_idx(val_acc, "max")
    idx_best_f1 = best_idx(val_macro_f1, "max")
    idx_min_loss = best_idx(val_loss, "min")
    idx_best_auroc = best_idx(val_auroc, "max")

    last_idx = len(epoch) - 1 if epoch else None

    def at(idx, arr):
        if idx is None or idx < 0 or idx >= len(arr):
            return None
        return arr[idx]

    best_by_acc = {
        "best_epoch_by_acc": (epoch[idx_best_acc] if (idx_best_acc is not None and idx_best_acc < len(epoch)) else None),
        "best_val_acc": at(idx_best_acc, val_acc),
        "best_val_macro_f1_at_best_acc": at(idx_best_acc, val_macro_f1),
        "best_val_loss_at_best_acc": at(idx_best_acc, val_loss),
        "best_val_auroc_at_best_acc": at(idx_best_acc, val_auroc),
        "best_train_acc_at_best_acc": at(idx_best_acc, train_acc),
        "best_train_macro_f1_at_best_acc": at(idx_best_acc, train_macro_f1),
        "best_train_loss_at_best_acc": at(idx_best_acc, train_loss),
        "lr_at_best_acc": at(idx_best_acc, lr_list),
    }

    best_by_f1 = {
        "best_epoch_by_macro_f1": (epoch[idx_best_f1] if (idx_best_f1 is not None and idx_best_f1 < len(epoch)) else None),
        "best_val_macro_f1": at(idx_best_f1, val_macro_f1),
        "val_acc_at_best_macro_f1": at(idx_best_f1, val_acc),
        "val_loss_at_best_macro_f1": at(idx_best_f1, val_loss),
        "val_auroc_at_best_macro_f1": at(idx_best_f1, val_auroc),
        "train_acc_at_best_macro_f1": at(idx_best_f1, train_acc),
        "train_macro_f1_at_best_macro_f1": at(idx_best_f1, train_macro_f1),
        "train_loss_at_best_macro_f1": at(idx_best_f1, train_loss),
        "lr_at_best_macro_f1": at(idx_best_f1, lr_list),
    }

    min_loss_info = {
        "epoch_min_val_loss": (epoch[idx_min_loss] if (idx_min_loss is not None and idx_min_loss < len(epoch)) else None),
        "min_val_loss": at(idx_min_loss, val_loss),
        "val_acc_at_min_loss": at(idx_min_loss, val_acc),
        "val_macro_f1_at_min_loss": at(idx_min_loss, val_macro_f1),
        "val_auroc_at_min_loss": at(idx_min_loss, val_auroc),
        "lr_at_min_val_loss": at(idx_min_loss, lr_list),
    }

    best_auroc_info = {
        "best_epoch_by_auroc": (epoch[idx_best_auroc] if (idx_best_auroc is not None and idx_best_auroc < len(epoch)) else None),
        "best_val_auroc": at(idx_best_auroc, val_auroc),
        "val_acc_at_best_auroc": at(idx_best_auroc, val_acc),
        "val_macro_f1_at_best_auroc": at(idx_best_auroc, val_macro_f1),
        "val_loss_at_best_auroc": at(idx_best_auroc, val_loss),
        "lr_at_best_auroc": at(idx_best_auroc, lr_list),
    }

    final_info = {
        "last_epoch": (epoch[last_idx] if last_idx is not None and last_idx < len(epoch) else None),
        "final_train_loss": at(last_idx, train_loss),
        "final_train_acc": at(last_idx, train_acc),
        "final_train_macro_f1": at(last_idx, train_macro_f1),
        "final_val_loss": at(last_idx, val_loss),
        "final_val_acc": at(last_idx, val_acc),
        "final_val_macro_f1": at(last_idx, val_macro_f1),
        "final_val_auroc": at(last_idx, val_auroc),
        "final_lr": at(last_idx, lr_list),
        "initial_lr": lr_list[0] if lr_list else None,
        "epochs_trained": len(epoch) if epoch else 0,
    }

    best_acc_metrics = (hist.get("best_acc_metrics") or {})
    def json_or_none(x):
        try:
            return json.dumps(x) if x is not None else None
        except Exception:
            return None

    best_acc_metrics_flat = {
        "bm_val_loss": best_acc_metrics.get("val_loss"),
        "bm_val_acc": best_acc_metrics.get("val_acc"),
        "bm_val_macro_f1": best_acc_metrics.get("val_macro_f1"),
        "bm_val_auroc": best_acc_metrics.get("val_auroc"),
        "bm_val_precision_macro": best_acc_metrics.get("val_precision_macro"),
        "bm_val_recall_macro": best_acc_metrics.get("val_recall_macro"),
        "bm_val_precision_weighted": best_acc_metrics.get("val_precision_weighted"),
        "bm_val_recall_weighted": best_acc_metrics.get("val_recall_weighted"),
        "bm_val_precision_micro": best_acc_metrics.get("val_precision_micro"),
        "bm_val_recall_micro": best_acc_metrics.get("val_recall_micro"),
        "bm_val_precision_per_class_json": json_or_none(best_acc_metrics.get("val_precision_per_class")),
        "bm_val_recall_per_class_json": json_or_none(best_acc_metrics.get("val_recall_per_class")),
        "bm_val_acc_per_class_json": json_or_none(best_acc_metrics.get("val_acc_per_class")),
        "bm_val_support_per_class_json": json_or_none(best_acc_metrics.get("val_support_per_class")),
    }

    effective_image_size = image_size_from_dir or norm_image_size
    file_ts = parse_timestamp_from_filename(Path(hist_path))

    row = {
        "root": str(root),
        "clahe": bool(clahe_flag),
        "model_dir": model_dir.name,
        "model_name": base_model_name,
        "image_size_from_dir": image_size_from_dir,
        "image_size_from_json": norm_image_size,
        "effective_image_size": effective_image_size,
        "history_file": str(hist_path),
        "history_timestamp": (file_ts.isoformat() if file_ts else None),
        "norm_mean_json": json.dumps(norm_mean) if norm_mean is not None else None,
        "norm_std_json": json.dumps(norm_std) if norm_std is not None else None,
    }

    row.update(best_by_acc)
    row.update(best_by_f1)
    row.update(min_loss_info)
    row.update(best_auroc_info)
    row.update(final_info)
    row.update(best_acc_metrics_flat)

    return row


def explode_epoch_history(run_row: Dict[str, Any]) -> pd.DataFrame:
    with open(run_row["history_file"], "r") as f:
        hist = json.load(f)

    epoch = hist.get("epoch", [])
    keys = [
        "train_loss", "train_acc", "train_macro_f1",
        "val_loss", "val_acc", "val_macro_f1", "val_auroc", "lr"
    ]
    arrays = {k: hist.get(k, []) for k in keys}
    max_len = max([len(epoch)] + [len(v) for v in arrays.values()] or [0])

    def get_at(arr, i):
        try:
            v = arr[i]
            return float(v) if v is not None else None
        except Exception:
            return None

    rows = []
    for i in range(max_len):
        rows.append({
            "history_file": run_row["history_file"],
            "model_dir": run_row["model_dir"],
            "model_name": run_row["model_name"],
            "clahe": run_row["clahe"],
            "effective_image_size": run_row["effective_image_size"],
            "epoch": epoch[i] if i < len(epoch) else None,
            **{k: get_at(arrays[k], i) for k in keys},
        })
    return pd.DataFrame(rows)


def scan_roots(roots: List[str]):
    summaries = []
    for root in roots:
        rpath = Path(root)
        if not rpath.exists():
            print(f"[WARN] Root does not exist: {rpath}")
            continue
        clahe_flag = (rpath.name.lower().endswith("clahe"))
        for model_dir in sorted([p for p in rpath.iterdir() if p.is_dir()]):
            row = summarize_run(rpath, model_dir, clahe_flag)
            if row is None:
                print(f"[WARN] No history JSON found in {model_dir}")
                continue
            summaries.append(row)

    summary_df = pd.DataFrame(summaries)

    history_frames = []
    for _, run_row in summary_df.iterrows():
        try:
            df = explode_epoch_history(run_row.to_dict())
            history_frames.append(df)
        except Exception as e:
            print(f"[WARN] Failed to explode history for {run_row.get('history_file')}: {e}")
    history_df = pd.concat(history_frames, ignore_index=True) if history_frames else pd.DataFrame()

    return summary_df, history_df


outdir = Path(OUTDIR)
outdir.mkdir(parents=True, exist_ok=True)

summary_df, history_df = scan_roots(ROOTS)

print(f"[INFO] Found {len(summary_df)} runs.")
print(f"[INFO] Summary columns: {list(summary_df.columns)}")
print(f"[INFO] Per-epoch rows: {len(history_df)}")

if WRITE_FORMAT in ("csv", "both"):
    summary_df.to_csv(outdir / "runs_summary.csv", index=False)
    history_df.to_csv(outdir / "runs_history.csv", index=False)
    print(f"[INFO] Wrote {outdir / 'runs_summary.csv'} and {outdir / 'runs_history.csv'}")

if WRITE_FORMAT in ("parquet", "both"):
    summary_df.to_parquet(outdir / "runs_summary.parquet", index=False)
    history_df.to_parquet(outdir / "runs_history.parquet", index=False)
    print(f"[INFO] Wrote {outdir / 'runs_summary.parquet'} and {outdir / 'runs_history.parquet'}")

# %%
# ==== CONFIG ====
RUNS_SUMMARY_CSV = "/home/muhammad_jabbar/saad_data/Term 251/Classification and Results/Results/runs_summary.csv"
MALIGNANT_CLASS_IDX = 2
ROUND = 4
# ===============

import json
from pathlib import Path
import pandas as pd
import numpy as np

p = Path(RUNS_SUMMARY_CSV)
if not p.exists():
    raise FileNotFoundError(f"Cannot find {RUNS_SUMMARY_CSV}")
df = pd.read_csv(p)

def first_non_null(*vals):
    for v in vals:
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            return v
    return np.nan

def get_macro_f1(row):
    return first_non_null(row.get("bm_val_macro_f1"),
                          row.get("best_val_macro_f1"),
                          row.get("final_val_macro_f1"))

def get_acc(row):
    return first_non_null(row.get("bm_val_acc"),
                          row.get("best_val_acc"),
                          row.get("final_val_acc"))

def get_auroc(row):
    return first_non_null(row.get("bm_val_auroc"),
                          row.get("best_val_auroc_at_best_acc"),
                          row.get("final_val_auroc"))

def get_malignant_recall(row):
    j = row.get("bm_val_recall_per_class_json")
    if pd.isna(j):
        return np.nan
    try:
        arr = json.loads(j)
        if isinstance(arr, list) and 0 <= MALIGNANT_CLASS_IDX < len(arr):
            return arr[MALIGNANT_CLASS_IDX]
    except Exception:
        pass
    return np.nan

# ---- build metric columns ----
dfm = df.copy()
dfm["macro_f1"]   = dfm.apply(get_macro_f1, axis=1)
dfm["acc"]        = dfm.apply(get_acc, axis=1)
dfm["auroc"]      = dfm.apply(get_auroc, axis=1)
dfm["mal_recall"] = dfm.apply(get_malignant_recall, axis=1)

# ensure effective_image_size exists
if "effective_image_size" not in dfm.columns:
    dfm["effective_image_size"] = dfm.get("image_size_from_dir")
    if "image_size_from_json" in dfm.columns:
        dfm["effective_image_size"] = dfm["effective_image_size"].fillna(dfm["image_size_from_json"])

KEYS = ["model_name", "effective_image_size"]

# ---- pick best single run per (model, size) for baseline and for CLAHE ----
df_base = dfm[dfm["clahe"] == False].copy()  # noqa: E712
df_base["_sort_macro_f1"] = df_base["macro_f1"].astype(float)
df_base["_sort_malrec"]   = df_base["mal_recall"].astype(float).fillna(-1)
df_base["_sort_auroc"]    = df_base["auroc"].astype(float).fillna(-1)
df_base_best = (
    df_base.sort_values(by=["_sort_macro_f1","_sort_malrec","_sort_auroc"], ascending=[False,False,False])
           .groupby(KEYS, as_index=False, sort=False)
           .head(1)
)

df_clahe = dfm[dfm["clahe"] == True].copy()  # noqa: E712
df_clahe["_sort_macro_f1"] = df_clahe["macro_f1"].astype(float)
df_clahe["_sort_malrec"]   = df_clahe["mal_recall"].astype(float).fillna(-1)
df_clahe["_sort_auroc"]    = df_clahe["auroc"].astype(float).fillna(-1)
df_clahe_best = (
    df_clahe.sort_values(by=["_sort_macro_f1","_sort_malrec","_sort_auroc"], ascending=[False,False,False])
            .groupby(KEYS, as_index=False, sort=False)
            .head(1)
)

# robust columns
for col in ["macro_f1","mal_recall","acc","auroc"]:
    if col not in df_base_best.columns:  df_base_best[col] = np.nan
    if col not in df_clahe_best.columns: df_clahe_best[col] = np.nan

# ---- merge baseline and CLAHE bests per (model, size) ----
merged = pd.merge(
    df_base_best[KEYS + ["macro_f1","mal_recall","acc","auroc"]],
    df_clahe_best[KEYS + ["macro_f1","mal_recall","acc","auroc"]],
    on=KEYS, how="left", suffixes=("_base","_clahe")
)

# ensure presence
for need in ["macro_f1_base","mal_recall_base","acc_base","auroc_base",
             "macro_f1_clahe","mal_recall_clahe","acc_clahe","auroc_clahe"]:
    if need not in merged.columns:
        merged[need] = np.nan

# ---------- TABLE 1: Top-5 ranked by BASELINE Macro-F1 (ties: mal recall, then macro-AUROC) ----------
ranked_baseline = merged.copy()
ranked_baseline["_tie_mal"] = ranked_baseline["mal_recall_base"].fillna(-1)
ranked_baseline["_tie_auc"] = ranked_baseline["auroc_base"].fillna(-1)
ranked_baseline = ranked_baseline.sort_values(
    by=["macro_f1_base","_tie_mal","_tie_auc"],
    ascending=[False,False,False]
)

top5_base = ranked_baseline.head(5).copy()

# Model label (append custom image size if present in folder name)
folder_size_map = df_base_best.set_index(KEYS)["image_size_from_dir"].to_dict()
def label_from_keys(r):
    custom_sz = folder_size_map.get((r["model_name"], r["effective_image_size"]))
    return f"{r['model_name']}{f' {int(custom_sz)}' if pd.notna(custom_sz) else ''}"

top5_base["Model"] = top5_base.apply(label_from_keys, axis=1)

# Deltas
top5_base["Δ Macro-F1"]         = top5_base["macro_f1_clahe"] - top5_base["macro_f1_base"]
top5_base["Δ Malignant Recall"] = top5_base["mal_recall_clahe"] - top5_base["mal_recall_base"]

table_base = top5_base[[
    "Model",
    "macro_f1_base", "macro_f1_clahe", "Δ Macro-F1",
    "mal_recall_base", "mal_recall_clahe", "Δ Malignant Recall",
    "acc_base", "acc_clahe"
]].rename(columns={
    "macro_f1_base": "Baseline Macro-F1",
    "macro_f1_clahe": "CLAHE Macro-F1",
    "mal_recall_base": "Baseline Malignant Recall",
    "mal_recall_clahe": "CLAHE Malignant Recall",
    "acc_base": "Baseline Acc",
    "acc_clahe": "CLAHE Acc",
})

print("\n=== Top-5 classifiers — ranked by BASELINE Macro-F1 ===")
print("Tie-breakers: (1) Malignant recall (higher wins), (2) Macro-AUROC at the baseline run (higher wins).")
print("Note: A number next to the model name indicates the custom image size used for training that variant.\n")
print(table_base.round(ROUND).to_string(index=False))

# ---------- TABLE 2: Top-5 ranked by OVERALL Macro-F1 (best of baseline vs CLAHE per model+size) ----------
overall = merged.copy()

# pick winning variant per row by Macro-F1 (handle NaNs)
base_f1  = overall["macro_f1_base"].astype(float)
clahe_f1 = overall["macro_f1_clahe"].astype(float)

# choose overall fields from the winning variant
overall["overall_macro_f1"] = np.where(
    (clahe_f1.fillna(-np.inf) > base_f1.fillna(-np.inf)), clahe_f1, base_f1
)
winner_is_clahe = (overall["overall_macro_f1"].values == clahe_f1.fillna(-np.inf).values)

overall["overall_mal"]  = np.where(winner_is_clahe, overall["mal_recall_clahe"], overall["mal_recall_base"])
overall["overall_auc"]  = np.where(winner_is_clahe, overall["auroc_clahe"],    overall["auroc_base"])
overall["overall_acc"]  = np.where(winner_is_clahe, overall["acc_clahe"],      overall["acc_base"])
overall["overall_src"]  = np.where(winner_is_clahe, "CLAHE", "Baseline")  # optional clarity

# rank by overall stats
ranked_overall = overall.sort_values(
    by=["overall_macro_f1","overall_mal","overall_auc"],
    ascending=[False,False,False]
).head(5).copy()

# consistent model label
ranked_overall["Model"] = ranked_overall.apply(label_from_keys, axis=1)

# table with same columns/purpose
table_overall = ranked_overall[[
    "Model",
    "macro_f1_base", "macro_f1_clahe",
    "mal_recall_base", "mal_recall_clahe",
    "acc_base", "acc_clahe"
]].assign(**{
    "Δ Macro-F1": ranked_overall["macro_f1_clahe"] - ranked_overall["macro_f1_base"],
    "Δ Malignant Recall": ranked_overall["mal_recall_clahe"] - ranked_overall["mal_recall_base"],
    # Optional: show which variant won the overall rank (comment out if not needed)
    # "Overall Winner": ranked_overall["overall_src"]
})[[
    "Model",
    "macro_f1_base", "macro_f1_clahe", "Δ Macro-F1",
    "mal_recall_base", "mal_recall_clahe", "Δ Malignant Recall",
    "acc_base", "acc_clahe"
]].rename(columns={
    "macro_f1_base": "Baseline Macro-F1",
    "macro_f1_clahe": "CLAHE Macro-F1",
    "mal_recall_base": "Baseline Malignant Recall",
    "mal_recall_clahe": "CLAHE Malignant Recall",
    "acc_base": "Baseline Acc",
    "acc_clahe": "CLAHE Acc",
})

print("\n=== Top-5 classifiers — ranked by OVERALL Macro-F1 (best of Baseline vs CLAHE per model+size) ===")
print("Tie-breakers use the winning variant’s metrics: (1) Malignant recall, (2) Macro-AUROC.")
print("Columns show both Baseline and CLAHE results for comparison; Δ columns = CLAHE − Baseline.\n")
print(table_overall.round(ROUND).to_string(index=False))

# ---------- EXTRA TABLES: treat CLAHE and non-CLAHE as different models ----------

CFG_KEYS = ["model_name", "effective_image_size", "clahe"]

# Build sort helpers once
dfm["_sort_macro_f1"] = dfm["macro_f1"].astype(float)
dfm["_sort_malrec"]   = dfm["mal_recall"].astype(float).fillna(-1)
dfm["_sort_acc"]      = dfm["acc"].astype(float).fillna(-1)
dfm["_sort_auroc"]    = dfm["auroc"].astype(float).fillna(-1)

# Best run per (model, size, clahe) by Macro-F1 (with tie-breakers)
best_per_cfg_for_f1 = (
    dfm.sort_values(by=["_sort_macro_f1","_sort_malrec","_sort_auroc"], ascending=[False,False,False])
       .groupby(CFG_KEYS, as_index=False, sort=False)
       .head(1)
)

# Best run per (model, size, clahe) by Accuracy (with tie-breakers)
best_per_cfg_for_acc = (
    dfm.sort_values(by=["_sort_acc","_sort_macro_f1","_sort_auroc"], ascending=[False,False,False])
       .groupby(CFG_KEYS, as_index=False, sort=False)
       .head(1)
)

# Label builder: append folder size if present; tag (+CLAHE) when True
def cfg_label(row):
    sz = row.get("image_size_from_dir")
    sz_str = f" {int(sz)}" if pd.notna(sz) else ""
    suffix = " (+CLAHE)" if bool(row.get("clahe")) else ""
    return f"{row.get('model_name','?')}{sz_str}{suffix}"

# ===== Table A: Top-5 by Macro-F1 (CLAHE models are separate) =====
top5_by_f1 = (
    best_per_cfg_for_f1
    .sort_values(by=["_sort_macro_f1","_sort_malrec","_sort_auroc"], ascending=[False,False,False])
    .head(5)
    .copy()
)
top5_by_f1["Model"] = top5_by_f1.apply(cfg_label, axis=1)

table_top5_f1 = top5_by_f1[[
    "Model",
    "macro_f1", "mal_recall", "acc", "auroc"
]].rename(columns={
    "macro_f1": "Macro-F1",
    "mal_recall": "Malignant Recall",
    "acc": "Accuracy",
    "auroc": "Macro-AUROC",
})

print("\n=== Top-5 models — ranked by Macro-F1 (treating CLAHE as a separate model) ===")
print("Tie-breakers: (1) Malignant recall (higher), (2) Macro-AUROC (higher).\n")
print(table_top5_f1.round(ROUND).to_string(index=False))

# ===== Table B: Top-5 by Accuracy (CLAHE models are separate) =====
top5_by_acc = (
    best_per_cfg_for_acc
    .sort_values(by=["_sort_acc","_sort_macro_f1","_sort_auroc"], ascending=[False,False,False])
    .head(5)
    .copy()
)
top5_by_acc["Model"] = top5_by_acc.apply(cfg_label, axis=1)

table_top5_acc = top5_by_acc[[
    "Model",
    "acc", "macro_f1", "mal_recall", "auroc"
]].rename(columns={
    "acc": "Accuracy",
    "macro_f1": "Macro-F1",
    "mal_recall": "Malignant Recall",
    "auroc": "Macro-AUROC",
})

print("\n=== Top-5 models — ranked by Accuracy (treating CLAHE as a separate model) ===")
print("Tie-breakers: (1) Macro-F1 (higher), (2) Macro-AUROC (higher).\n")
print(table_top5_acc.round(ROUND).to_string(index=False))

# Optional saves:
# table_top5_f1.round(ROUND).to_csv("/home/muhammad_jabbar/saad_data/Term 251/Classification and Results/Results/top5_by_f1_separate.csv", index=False)
# table_top5_acc.round(ROUND).to_csv("/home/muhammad_jabbar/saad_data/Term 251/Classification and Results/Results/top5_by_acc_separate.csv", index=False)


# Optionally save:
# table_base.round(ROUND).to_csv("/home/muhammad_jabbar/saad_data/Term 251/Classification and Results/Results/top5_table_baseline_rank.csv", index=False)
# table_overall.round(ROUND).to_csv("/home/muhammad_jabbar/saad_data/Term 251/Classification and Results/Results/top5_table_overall_rank.csv", index=False)


# %%
# ==== CONFIG ====
RUNS_SUMMARY_CSV = "/home/muhammad_jabbar/saad_data/Term 251/Classification and Results/Results/runs_summary.csv"
MALIGNANT_CLASS_IDX = 2   # 0: no tumor, 1: benign, 2: malignant
VAL_FMT = "{:.3f}"        # numeric label format
SAVE_DIR = None           # e.g., "/home/.../Results/figs" or None to just show

# Palettes (sequential for rankings, diverging for deltas)
SEQ_OVERALL  = "viridis"     # e.g. "viridis","plasma","magma","cividis","YlGnBu","Blues"
SEQ_BASELINE = "YlGnBu"      # e.g. "PuBuGn","BuGn","Greens","Oranges"
SEQ_CLAHE    = "Oranges"     # e.g. "YlOrRd","Purples","Reds"
DIV_DELTA    = "RdBu_r"      # e.g. "RdBu_r","coolwarm","Spectral","RdYlGn_r"
# ===============

import json
from pathlib import Path
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid", context="talk")

# ---- load summary (CSV) ----
p = Path(RUNS_SUMMARY_CSV)
if not p.exists():
    raise FileNotFoundError(f"Cannot find {RUNS_SUMMARY_CSV}")
df = pd.read_csv(p)

# ---- helpers to pick metrics from the row ----
def first_non_null(*vals):
    for v in vals:
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            return v
    return np.nan

def get_macro_f1(row):
    return first_non_null(row.get("bm_val_macro_f1"),
                          row.get("best_val_macro_f1"),
                          row.get("final_val_macro_f1"))

def get_acc(row):
    return first_non_null(row.get("bm_val_acc"),
                          row.get("best_val_acc"),
                          row.get("final_val_acc"))

def get_auroc(row):
    return first_non_null(row.get("bm_val_auroc"),
                          row.get("best_val_auroc_at_best_acc"),
                          row.get("final_val_auroc"))

def get_malignant_recall(row):
    j = row.get("bm_val_recall_per_class_json")
    if pd.isna(j):
        return np.nan
    try:
        arr = json.loads(j)
        if isinstance(arr, list) and 0 <= MALIGNANT_CLASS_IDX < len(arr):
            return arr[MALIGNANT_CLASS_IDX]
    except Exception:
        pass
    return np.nan

dfm = df.copy()
dfm["macro_f1"]   = dfm.apply(get_macro_f1, axis=1)
dfm["acc"]        = dfm.apply(get_acc, axis=1)
dfm["auroc"]      = dfm.apply(get_auroc, axis=1)
dfm["mal_recall"] = dfm.apply(get_malignant_recall, axis=1)

# --- ensure an always-populated size key ---
if "effective_image_size" not in dfm.columns:
    dfm["effective_image_size"] = dfm.get("image_size_from_dir")
    if "image_size_from_json" in dfm.columns:
        dfm["effective_image_size"] = dfm["effective_image_size"].fillna(dfm["image_size_from_json"])

# Labels: show custom size only if folder had it
def make_label(row, include_clahe=True):
    size = row.get("image_size_from_dir")
    size_str = f" {int(size)}" if pd.notna(size) else ""
    base = f"{row.get('model_name','?')}{size_str}"
    return f"{base} (+CLAHE)" if include_clahe and bool(row.get("clahe")) else base

dfm["label_overall"] = dfm.apply(make_label, axis=1, include_clahe=True)
dfm["label_base"]    = dfm.apply(make_label, axis=1, include_clahe=False)

# Keep rows with macro_f1
dfm = dfm[~dfm["macro_f1"].isna()].copy()

# Sort helpers for Macro-F1 (primary), malignant recall (tie #1), AUROC (tie #2)
dfm["_sort_macro_f1"] = dfm["macro_f1"].astype(float)
dfm["_sort_malrec"]   = dfm["mal_recall"].astype(float).fillna(-1)
dfm["_sort_auroc"]    = dfm["auroc"].astype(float).fillna(-1)

# ----- plotting helpers (seaborn, professional style) -----
def _palette_for_values(values, palette_name, n=256, center=None):
    """Per-bar colors from seaborn palette. If center is provided, values are mapped symmetrically."""
    vals = np.array(values, dtype=float)
    pal = sns.color_palette(palette_name, n)
    if len(vals) == 0 or np.all(~np.isfinite(vals)):
        return [pal[int(0.6*(n-1))]] * len(vals)

    if center is not None and np.isfinite(center):
        maxabs = np.nanmax(np.abs(vals - center))
        if not np.isfinite(maxabs) or maxabs == 0:
            idx = int(0.5*(n-1))
            return [pal[idx]] * len(vals)
        vmin, vmax = center - maxabs, center + maxabs
    else:
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            idx = int(0.6*(n-1))
            return [pal[idx]] * len(vals)

    scaled = (vals - vmin) / (vmax - vmin)
    idxs = np.clip((scaled * (n-1)).round().astype(int), 0, n-1)
    return [pal[i] for i in idxs]

def _format_val(v, fmt):
    if callable(fmt):
        try:
            return fmt(v)
        except Exception:
            return str(v)
    try:
        return fmt.format(v)
    except Exception:
        return str(v)

def _symmetric_xlim(values, extra_ratio=0.1):
    v = np.asarray(values, dtype=float)
    if v.size == 0 or np.all(~np.isfinite(v)):
        return (-1, 1)
    maxabs = np.nanmax(np.abs(v))
    if not np.isfinite(maxabs) or maxabs == 0:
        maxabs = 1.0
    lim = maxabs * (1 + extra_ratio)
    return (-lim, lim)

def plot_ranked_barh(values, labels, title, xlabel, palette, fmt=VAL_FMT,
                     xlim=None, show_zero_line=False, center=None, save_as=None):
    """Clean horizontal bar chart with per-bar palette mapping; BEST AT TOP."""
    labels = list(labels)
    values = np.array(values, dtype=float)

    # seaborn draws categories from bottom→top. To put BEST at TOP,
    # pass the reversed order of labels (worst ... best).
    order = list(labels)

    # Colors must follow the plotted order
    colors = _palette_for_values(values, palette, center=center)

    plot_df = pd.DataFrame({"label": labels, "value": values})

    fig, ax = plt.subplots(figsize=(12, max(6, 0.40*len(plot_df))))
    sns.barplot(
        data=plot_df,
        y="label", x="value",
        order=order,                 # ensures top→bottom ranking
        palette=colors,
        edgecolor="none", ax=ax
    )

    # annotate values at bar end in the plotted order
    vals_ordered = plot_df.set_index("label").loc[order, "value"].values
    xr = (np.nanmax(vals_ordered) - np.nanmin(vals_ordered)) if np.isfinite(np.nanmax(vals_ordered) - np.nanmin(vals_ordered)) else 1.0
    offset = 0.01 * xr if xr != 0 else 0.02
    for patch, val in zip(ax.patches, vals_ordered):
        y = patch.get_y() + patch.get_height()/2
        x = patch.get_width()
        ax.text(x + offset if np.isfinite(x) else 0.0, y, _format_val(val, fmt),
                va="center", ha="left", fontsize=10)

    if xlim is not None:
        ax.set_xlim(xlim)
    if show_zero_line:
        ax.axvline(0, color="#7a7a7a", linewidth=1, alpha=0.6)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("")  # cleaner
    ax.set_title(title, fontsize=16, weight="bold")

    # subtle styling
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.tick_params(axis="both", labelsize=10)

    plt.tight_layout()
    if SAVE_DIR and save_as:
        out = Path(SAVE_DIR) / save_as
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=220, bbox_inches="tight")
    plt.show()

# ========== Overall rankings by Macro-F1 ==========
df_all_f1 = dfm.sort_values(by=["_sort_macro_f1","_sort_malrec","_sort_auroc"], ascending=[False,False,False])
plot_ranked_barh(
    df_all_f1["macro_f1"].values,
    df_all_f1["label_overall"].values,
    "Overall Ranking by Macro-F1 (All Runs)",
    "Macro-F1",
    SEQ_OVERALL,
    fmt=VAL_FMT,
    xlim=(0,1),
    save_as="overall_ranking_macroF1.png"
)

# ========== Overall rankings by Accuracy ==========
df_all_acc = dfm.sort_values(by=["acc","_sort_macro_f1","_sort_auroc"], ascending=[False,False,False])
plot_ranked_barh(
    df_all_acc["acc"].values,
    df_all_acc["label_overall"].values,
    "Overall Ranking by Accuracy (All Runs)",
    "Accuracy",
    SEQ_OVERALL,
    fmt=VAL_FMT,
    xlim=(0,1),
    save_as="overall_ranking_accuracy.png"
)

# ========== Baseline-only rankings by Macro-F1 ==========
df_base = dfm[dfm["clahe"] == False].copy()  # noqa: E712
df_base_f1 = df_base.sort_values(by=["_sort_macro_f1","_sort_malrec","_sort_auroc"], ascending=[False,False,False])
plot_ranked_barh(
    df_base_f1["macro_f1"].values,
    df_base_f1["label_base"].values,
    "Baseline Only — Ranking by Macro-F1",
    "Macro-F1",
    SEQ_BASELINE,
    fmt=VAL_FMT,
    xlim=(0,1),
    save_as="baseline_ranking_macroF1.png"
)

# ========== Baseline-only rankings by Accuracy ==========
df_base_acc = df_base.sort_values(by=["acc","_sort_macro_f1","_sort_auroc"], ascending=[False,False,False])
plot_ranked_barh(
    df_base_acc["acc"].values,
    df_base_acc["label_base"].values,
    "Baseline Only — Ranking by Accuracy",
    "Accuracy",
    SEQ_BASELINE,
    fmt=VAL_FMT,
    xlim=(0,1),
    save_as="baseline_ranking_accuracy.png"
)

# ========== CLAHE-only rankings by Macro-F1 ==========
df_clahe = dfm[dfm["clahe"] == True].copy()  # noqa: E712
df_clahe_f1 = df_clahe.sort_values(by=["_sort_macro_f1","_sort_malrec","_sort_auroc"], ascending=[False,False,False])
plot_ranked_barh(
    df_clahe_f1["macro_f1"].values,
    df_clahe_f1["label_base"].values,
    "CLAHE Only — Ranking by Macro-F1",
    "Macro-F1",
    SEQ_CLAHE,
    fmt=VAL_FMT,
    xlim=(0,1),
    save_as="clahe_ranking_macroF1.png"
)

# ========== CLAHE-only rankings by Accuracy ==========
df_clahe_acc = df_clahe.sort_values(by=["acc","_sort_macro_f1","_sort_auroc"], ascending=[False,False,False])
plot_ranked_barh(
    df_clahe_acc["acc"].values,
    df_clahe_acc["label_base"].values,
    "CLAHE Only — Ranking by Accuracy",
    "Accuracy",
    SEQ_CLAHE,
    fmt=VAL_FMT,
    xlim=(0,1),
    save_as="clahe_ranking_accuracy.png"
)

# -------- Prepare Top-5 (by baseline Macro-F1; ties: malignant recall, then AUROC) --------
KEYS = ["model_name", "effective_image_size"]

df_base_best = (
    df_base.sort_values(by=["_sort_macro_f1","_sort_malrec","_sort_auroc"], ascending=[False,False,False])
           .groupby(KEYS, as_index=False, sort=False)
           .head(1)
)
df_clahe_best = (
    df_clahe.sort_values(by=["_sort_macro_f1","_sort_malrec","_sort_auroc"], ascending=[False,False,False])
            .groupby(KEYS, as_index=False, sort=False)
            .head(1)
)

# Robust columns
for col in ["macro_f1","mal_recall","acc","auroc"]:
    if col not in df_base_best.columns:  df_base_best[col] = np.nan
    if col not in df_clahe_best.columns: df_clahe_best[col] = np.nan

merged = pd.merge(
    df_base_best[KEYS + ["macro_f1","mal_recall","acc","auroc"]],
    df_clahe_best[KEYS + ["macro_f1","mal_recall","acc"]],
    on=KEYS, how="left", suffixes=("_base","_clahe")
)
for need in ["macro_f1_base","mal_recall_base","acc_base","auroc_base",
             "macro_f1_clahe","mal_recall_clahe","acc_clahe"]:
    if need not in merged.columns:
        merged[need] = np.nan

ranked = merged.copy()
ranked["_tie_mal"] = ranked["mal_recall_base"].fillna(-1)
ranked["_tie_auc"] = ranked["auroc_base"].fillna(-1)
ranked = ranked.sort_values(by=["macro_f1_base","_tie_mal","_tie_auc"], ascending=[False,False,False])

top5 = ranked.head(5).copy()

# Labels for Top-5: show custom folder size if available
folder_size_map = df_base_best.set_index(KEYS)["image_size_from_dir"].to_dict()
def label_from_row(r):
    custom_sz = folder_size_map.get((r["model_name"], r["effective_image_size"]))
    return f"{r['model_name']}{f' {int(custom_sz)}' if pd.notna(custom_sz) else ''}"

top5["Model"] = top5.apply(label_from_row, axis=1)

# ---- Δ Macro-F1 (CLAHE − baseline) ----
top5["Δ_macro_f1"] = top5["macro_f1_clahe"] - top5["macro_f1_base"]
d1 = top5.dropna(subset=["macro_f1_base","macro_f1_clahe"]).copy().sort_values(by="Δ_macro_f1", ascending=False)
xlim_delta_f1 = _symmetric_xlim(d1["Δ_macro_f1"].values, extra_ratio=0.15)
plot_ranked_barh(
    d1["Δ_macro_f1"].values,
    d1["Model"].values,
    "Top-5 (Ranked by Baseline Macro-F1) — Δ Macro-F1 (CLAHE − Baseline)",
    "Δ Macro-F1",
    DIV_DELTA,
    fmt=lambda v: f"+{VAL_FMT.format(v)}" if (isinstance(v,(int,float)) and v>=0) else VAL_FMT.format(v),
    xlim=xlim_delta_f1,
    show_zero_line=True,
    save_as="top5_delta_macroF1.png"
)

# ---- Δ Accuracy (CLAHE − baseline) ----
top5["Δ_acc"] = top5["acc_clahe"] - top5["acc_base"]
d2 = top5.dropna(subset=["acc_base","acc_clahe"]).copy().sort_values(by="Δ_acc", ascending=False)
xlim_delta_acc = _symmetric_xlim(d2["Δ_acc"].values, extra_ratio=0.15)
plot_ranked_barh(
    d2["Δ_acc"].values,
    d2["Model"].values,
    "Top-5 (Ranked by Baseline Macro-F1) — Δ Accuracy (CLAHE − Baseline)",
    "Δ Accuracy",
    DIV_DELTA,
    fmt=lambda v: f"+{VAL_FMT.format(v)}" if (isinstance(v,(int,float)) and v>=0) else VAL_FMT.format(v),
    xlim=xlim_delta_acc,
    show_zero_line=True,
    save_as="top5_delta_accuracy.png"
)


# %%
# ==== CONFIG ====
RUNS_SUMMARY_CSV = "/home/muhammad_jabbar/saad_data/Term 251/Classification and Results/Results/runs_summary.csv"
VAL_FMT = "{:.3f}"         # numeric label format
SAVE_DIR = None            # e.g., "/home/.../Results/figs" or None to just show
DIV_DELTA = "RdBu_r"       # diverging palette for deltas (good options: "RdBu_r","coolwarm","Spectral","RdYlGn_r")
# ===============

from pathlib import Path
import json
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid", context="talk")

# ---------- Load ----------
p = Path(RUNS_SUMMARY_CSV)
if not p.exists():
    raise FileNotFoundError(f"Cannot find {RUNS_SUMMARY_CSV}")
df = pd.read_csv(p)

# ---------- Metric helpers ----------
def first_non_null(*vals):
    for v in vals:
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            return v
    return np.nan

def get_macro_f1(r):
    return first_non_null(r.get("bm_val_macro_f1"),
                          r.get("best_val_macro_f1"),
                          r.get("final_val_macro_f1"))

def get_acc(r):
    return first_non_null(r.get("bm_val_acc"),
                          r.get("best_val_acc"),
                          r.get("final_val_acc"))

# ---------- Build metrics ----------
dfm = df.copy()
dfm["macro_f1"] = dfm.apply(get_macro_f1, axis=1)
dfm["acc"]      = dfm.apply(get_acc, axis=1)

# robust size key (pairing baseline↔CLAHE per model+size)
if "effective_image_size" not in dfm.columns:
    dfm["effective_image_size"] = dfm.get("image_size_from_dir")
    if "image_size_from_json" in dfm.columns:
        dfm["effective_image_size"] = dfm["effective_image_size"].fillna(dfm["image_size_from_json"])

KEYS = ["model_name", "effective_image_size"]

# ---------- Best per (model,size) for baseline and CLAHE ----------
df_base = dfm[dfm["clahe"] == False].copy()   # baseline
df_base["_sort_macro_f1"] = df_base["macro_f1"].astype(float)
df_base["_sort_acc"]      = df_base["acc"].astype(float)
df_base_best = (
    df_base.sort_values(by=["_sort_macro_f1","_sort_acc"], ascending=[False, False])
           .groupby(KEYS, as_index=False, sort=False)
           .head(1)
)

df_clahe = dfm[dfm["clahe"] == True].copy()   # CLAHE
df_clahe["_sort_macro_f1"] = df_clahe["macro_f1"].astype(float)
df_clahe["_sort_acc"]      = df_clahe["acc"].astype(float)
df_clahe_best = (
    df_clahe.sort_values(by=["_sort_macro_f1","_sort_acc"], ascending=[False, False])
            .groupby(KEYS, as_index=False, sort=False)
            .head(1)
)

# ---------- Merge baseline↔CLAHE and compute deltas ----------
merged = pd.merge(
    df_base_best[KEYS + ["macro_f1","acc","image_size_from_dir"]],
    df_clahe_best[KEYS + ["macro_f1","acc"]],
    on=KEYS, how="inner", suffixes=("_base","_clahe")
)

# Label model with custom size only if it appeared in the folder name
def label_row(r):
    sz = r.get("image_size_from_dir")
    sz_str = f" {int(sz)}" if pd.notna(sz) else ""
    return f"{r['model_name']}{sz_str}"

merged["Model"] = merged.apply(label_row, axis=1)

merged["Δ_macro_f1"] = merged["macro_f1_clahe"].astype(float) - merged["macro_f1_base"].astype(float)
merged["Δ_acc"]      = merged["acc_clahe"].astype(float)      - merged["acc_base"].astype(float)

# ---------- Plot helpers ----------
def _format_val(v, fmt):
    try:
        return fmt.format(v)
    except Exception:
        return str(v)

def _symmetric_xlim(values, extra_ratio=0.1):
    v = np.asarray(values, dtype=float)
    if v.size == 0 or np.all(~np.isfinite(v)): return (-1, 1)
    maxabs = np.nanmax(np.abs(v))
    if not np.isfinite(maxabs) or maxabs == 0: maxabs = 1.0
    lim = maxabs * (1 + extra_ratio)
    return (-lim, lim)

def plot_delta_hbar(delta_series, labels, title, xlabel, palette=DIV_DELTA, save_as=None):
    # Sort by delta descending → best improvements at top
    plot_df = pd.DataFrame({"label": labels, "delta": delta_series}).sort_values("delta", ascending=False)
    order = list(plot_df["label"])  # keep that order top→bottom

    fig, ax = plt.subplots(figsize=(12, max(6, 0.40*len(plot_df))))
    sns.barplot(
        data=plot_df, y="label", x="delta",
        order=order, palette=sns.color_palette(palette, len(plot_df)),
        edgecolor="none", ax=ax
    )

    # labels at bar end (with + sign for positive)
    vals = plot_df.set_index("label").loc[order, "delta"].values
    xr = (np.nanmax(vals) - np.nanmin(vals)) if np.isfinite(np.nanmax(vals) - np.nanmin(vals)) else 1.0
    offset = 0.01 * xr if xr != 0 else 0.02
    for patch, val in zip(ax.patches, vals):
        y = patch.get_y() + patch.get_height()/2
        x = patch.get_width()
        sign = "+" if np.isfinite(val) and val >= 0 else ""
        ax.text(x + offset if np.isfinite(x) else 0.0, y, f"{sign}{_format_val(val, VAL_FMT)}",
                va="center", ha="left", fontsize=10)

    # symmetric x-limits around zero look clean for deltas
    ax.set_xlim(_symmetric_xlim(vals, extra_ratio=0.15))
    ax.axvline(0, color="#7a7a7a", linewidth=1, alpha=0.6)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("")
    ax.set_title(title, fontsize=16, weight="bold")

    # styling
    for s in ["top","right","left","bottom"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.tick_params(axis="both", labelsize=10)

    plt.tight_layout()
    if SAVE_DIR and save_as:
        out = Path(SAVE_DIR) / save_as
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=220, bbox_inches="tight")
    plt.show()

# ---------- Plot: Δ Macro-F1 for all models ----------
plot_delta_hbar(
    merged["Δ_macro_f1"].values,
    merged["Model"].values,
    "Δ Macro-F1 (CLAHE − Baseline) — All Models",
    "Δ Macro-F1",
    palette=DIV_DELTA,
    save_as="delta_macroF1_all_models.png"
)

# ---------- Plot: Δ Accuracy for all models ----------
plot_delta_hbar(
    merged["Δ_acc"].values,
    merged["Model"].values,
    "Δ Accuracy (CLAHE − Baseline) — All Models",
    "Δ Accuracy",
    palette=DIV_DELTA,
    save_as="delta_accuracy_all_models.png"
)



