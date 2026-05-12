import os
import re
import random
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms, models
from torchvision.models import ResNet50_Weights
from PIL import Image
from tqdm.auto import tqdm
import kagglehub
import SimpleITK as sitk
from sklearn.metrics import (
    roc_curve,roc_auc_score,
    precision_recall_curve,average_precision_score,)



# Set seed for reproducibility
base_seed = 42
random.seed(base_seed)
np.random.seed(base_seed)
torch.manual_seed(base_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(base_seed)


def set_all_seeds(seed: int):
    """Set random seeds across libraries"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



# Set filepaths, including saving LUNA16 to data/Lung_Cancer directory instead of cache
PREFERRED_LUNA_ROOT = Path("/data/Lung_Cancer/LUNA16")
PREFERRED_LUNA_ROOT.mkdir(parents=True, exist_ok=True)

luna_root = PREFERRED_LUNA_ROOT

MALIGNANCY_CSV_PATH = luna_root / "lidc_malignancy_mapping.csv"
REPEATED_RUNS_DIR = luna_root / "repeated_split_outputs"
REPEATED_RUNS_DIR.mkdir(parents=True, exist_ok=True)
COMBINED_RESULTS_PATH = luna_root / "resnet50_luna16_repeated_split_results.csv"
BEST_SPLIT_GRADCAM_DIR = luna_root / "best_split_gradcam_outputs"
BEST_SPLIT_GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
BEST_SPLIT_GRADCAM_SUMMARY_PATH = luna_root / "best_split_gradcam_summary.csv"

# Model paramaters
batch_size = 16
patch_size = 224
epochs = 20
patience = 5
min_delta = 1e-4
num_workers = 8
# Set to 1, since dataset is already balanced
malignant_weight_boost = 1.0
precision_floor = 0.60
threshold_grid = np.linspace(0.10, 0.90, 81)
window_center = -600.0
window_width = 1500.0
n_repeats = 5
split_seeds = [42, 43, 44, 45, 46]
train_ratio = 0.70
val_ratio = 0.15
test_ratio = 0.15




def _luna_annotations_has_coords(csv_path) -> bool:
    """Check whether LUNA annotations CSV contains
    the correct coordinate columns"""
    try:
        header_cols = set(pd.read_csv(csv_path, nrows=0).columns)
    except Exception:
        return False
    return {"seriesuid", "coordX", "coordY", "coordZ"}.issubset(header_cols)


def crop_patch_with_padding(slice2d: np.ndarray, x_idx: int, y_idx: int, p: int) -> np.ndarray:
    """"Crop a fixed size square patch form a 2D image"""
    h, w = slice2d.shape
    half = p // 2
    x0 = x_idx - half
    y0 = y_idx - half
    x1 = x0 + p
    y1 = y0 + p

    patch = np.zeros((p, p), dtype=np.float32)

    src_x0 = max(x0, 0)
    src_y0 = max(y0, 0)
    src_x1 = min(x1, w)
    src_y1 = min(y1, h)
    dst_x0 = src_x0 - x0
    dst_y0 = src_y0 - y0
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y1 = dst_y0 + (src_y1 - src_y0)

    if src_x1 > src_x0 and src_y1 > src_y0:
        patch[dst_y0:dst_y1, dst_x0:dst_x1] = slice2d[src_y0:src_y1, src_x0:src_x1]
    return patch


def metrics_from_probs(y_true, p_pos, thr, beta=2.0):
    """Compute binary classification metrics from positive-class probabilities"""
    beta2 = beta * beta
    y_pred = (p_pos >= thr).astype(np.int32)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    p_m = tp / max(tp + fp, 1)
    r_m = tp / max(tp + fn, 1)
    f1_m = 2 * p_m * r_m / max(p_m + r_m, 1e-12)
    f2_m = (1 + beta2) * p_m * r_m / max(beta2 * p_m + r_m, 1e-12)
    p_b = tn / max(tn + fn, 1)
    r_b = tn / max(tn + fp, 1)
    f1_b = 2 * p_b * r_b / max(p_b + r_b, 1e-12)
    macro_f1 = 0.5 * (f1_m + f1_b)
    specificity = tn / max(tn + fp, 1)
    npv = tn / max(tn + fn, 1)

    return {
        "acc": acc,
        "precision_m": p_m,"recall_m": r_m,
        "sensitivity": r_m,
        "specificity": specificity,"npv": npv,
        "f1_m": f1_m,"f2_m": f2_m,"f1_b": f1_b,
        "macro_f1": macro_f1,"tp": tp,
        "tn": tn,"fp": fp,"fn": fn,
    }


def tensor_to_display_image(img_tensor):
    """Convert PyTorch image tensor into NumPy image"""
    imagenet_mean = np.array([0.485, 0.456, 0.406])
    imagenet_std = np.array([0.229, 0.224, 0.225])
    img = img_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = img * imagenet_std + imagenet_mean
    img = np.clip(img, 0, 1)
    return img


class GradCAM:
    """Grad-CAM utility function. Register CNN layers, store activations and gradients, and
    build a pixel map of model predictions"""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        self.forward_handle = self.target_layer.register_forward_hook(self._forward_hook)
        self.backward_handle = self.target_layer.register_full_backward_hook(self._backward_hook)

    # store gradients
    def _forward_hook(self, module, input, output):
        self.activations = output.detach()
    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    def generate(self, input_tensor, class_idx):
        """Create grad-cam heatmap for a selected class"""
        self.model.zero_grad()

        output = self.model(input_tensor)
        score = output[:, class_idx].sum()
        score.backward()
        gradients = self.gradients
        activations = self.activations
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()
        cam = cam - cam.min()
        cam = cam / max(cam.max(), 1e-8)

        return cam
        # Prevent stale references by removing hooks
    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()


def save_gradcam_overlay(display_img, cam, save_path, title):
    """Save grad-cam images"""
    plt.figure(figsize=(6, 6))
    plt.imshow(display_img, cmap="gray")
    plt.imshow(cam, cmap="jet", alpha=0.45)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_loss_curve(completed_epochs, train_losses, val_losses, save_path):
    """Save training-validation loss curve"""
    plt.figure(figsize=(7, 5))
    plt.plot(completed_epochs, train_losses, marker="o", label="Training loss")
    plt.plot(completed_epochs, val_losses, marker="o", label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss Across Epochs")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_roc_curve(y_true, y_prob, save_path, split_seed):
    """Save roc curve"""
    auc_roc = roc_auc_score(y_true, y_prob)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"AUC = {auc_roc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - ResNet50 on LUNA16 (split_seed={split_seed})")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    return auc_roc


def save_pr_curve(y_true, y_prob, save_path, split_seed):
    """Save precision recall curve"""
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap_score = average_precision_score(y_true, y_prob)
    plt.figure(figsize=(6, 6))
    plt.plot(recall, precision, label=f"AP = {ap_score:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve - ResNet50 on LUNA16 (split_seed={split_seed})")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    return ap_score



# LUNA16 download
annotations_csv = luna_root / "annotations.csv"
candidates_csv = luna_root / "candidates.csv"
# Automatically load dataset from kaggle if the annotation file is missing
if (not annotations_csv.exists()) or (not _luna_annotations_has_coords(annotations_csv)):
    found = False

    for slug in ["avc0706/luna16", "fanbyprinciple/luna-lung-cancer-dataset"]:
        try:
            download_root = Path(kagglehub.dataset_download(slug))
            # search for annotation file
            ann_path = next(download_root.rglob("annotations.csv"), None)
            if ann_path is not None and _luna_annotations_has_coords(ann_path):
                luna_root = download_root
                annotations_csv = ann_path
                # candidate file
                cand_path = next(download_root.rglob("candidates.csv"), None)
                candidates_csv = cand_path if cand_path is not None else (luna_root / "candidates.csv")
                # Update output paths
                MALIGNANCY_CSV_PATH = luna_root / "lidc_malignancy_mapping.csv"
                REPEATED_RUNS_DIR = luna_root / "repeated_split_outputs"
                REPEATED_RUNS_DIR.mkdir(parents=True, exist_ok=True)
                COMBINED_RESULTS_PATH = luna_root / "resnet50_luna16_repeated_split_results.csv"
                BEST_SPLIT_GRADCAM_DIR = luna_root / "best_split_gradcam_outputs"
                BEST_SPLIT_GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
                BEST_SPLIT_GRADCAM_SUMMARY_PATH = luna_root / "best_split_gradcam_summary.csv"
                found = True
                break
        except Exception as e:
            print(f"Dataset download attempt failed for {slug}: {e}")
    # stop execution if annotations files is not present
    if not found:
        raise FileNotFoundError(
            "Could not locate a usable LUNA16 annotations.csv with "
            "seriesuid/coordX/coordY/coordZ. Set PREFERRED_LUNA_ROOT manually "
            "to your downloaded LUNA16 dataset directory."
        )
print("Using LUNA16 root:", luna_root)
print("Using annotations CSV:", annotations_csv)
print("Using candidates CSV:", candidates_csv)


# Load Luna Annotations
annotations_df = pd.read_csv(annotations_csv)

required_cols = {"seriesuid", "coordX", "coordY", "coordZ"}
missing = required_cols - set(annotations_df.columns)
if missing:
    raise ValueError(
        "annotations.csv is missing required columns: "
        f"{sorted(missing)}. Found: {annotations_df.columns.tolist()}"
    )

print("annotations.csv columns:", annotations_df.columns.tolist())


# Download malignancy mapping
GIST_URL = (
    "https://gist.githubusercontent.com/CJPerez-Dev/2413681d623b40050f93ded2c888dee5/"
    "raw/bda4a9c694d0236f9bab5738b94ba96885dd9e13/lidc_malignancy_mapping.csv"
)
# download mapping file if not present already
if not MALIGNANCY_CSV_PATH.exists():
    print(f"Downloading malignancy mapping CSV from: {GIST_URL}")
    try:
        urllib.request.urlretrieve(GIST_URL, str(MALIGNANCY_CSV_PATH))
    except Exception as e:
        raise RuntimeError(
            "Failed to download lidc_malignancy_mapping.csv. "
            "Check internet access or place the file manually in the LUNA16 directory."
        ) from e

mal_df = pd.read_csv(MALIGNANCY_CSV_PATH)

mal_cols = [c for c in mal_df.columns if "malig" in c.lower()]
if not mal_cols:
    raise ValueError(
        f"Could not find malignancy column in mapping CSV. Found: {mal_df.columns.tolist()}"
    )

malignancy_score_col = mal_cols[0]
# Ensure the coordidanate columns exist, regardless of capitalization
coord_cols = ["coordX", "coordY", "coordZ"]
if not set(coord_cols).issubset(set(mal_df.columns)):
    lower_map = {c.lower(): c for c in mal_df.columns}
    coordX = lower_map.get("coordx")
    coordY = lower_map.get("coordy")
    coordZ = lower_map.get("coordz")

    if coordX is None or coordY is None or coordZ is None:
        raise ValueError(
            f"Mapping CSV must contain coordX/coordY/coordZ. Found: {mal_df.columns.tolist()}"
        )

    mal_df = mal_df.rename(columns={coordX: "coordX", coordY: "coordY", coordZ: "coordZ"})

if malignancy_score_col != "malignancy":
    mal_df = mal_df.rename(columns={malignancy_score_col: "malignancy"})

if "seriesuid" not in mal_df.columns:
    raise ValueError(f"Mapping CSV must contain 'seriesuid'. Found: {mal_df.columns.tolist()}")



# Merge Luna annotations and malignancy scores
LUNA_ROUND = 2

annotations_df["coordX_r"] = annotations_df["coordX"].round(LUNA_ROUND)
annotations_df["coordY_r"] = annotations_df["coordY"].round(LUNA_ROUND)
annotations_df["coordZ_r"] = annotations_df["coordZ"].round(LUNA_ROUND)

mal_df["coordX_r"] = mal_df["coordX"].round(LUNA_ROUND)
mal_df["coordY_r"] = mal_df["coordY"].round(LUNA_ROUND)
mal_df["coordZ_r"] = mal_df["coordZ"].round(LUNA_ROUND)

merged = annotations_df.merge(
    mal_df[["seriesuid", "coordX_r", "coordY_r", "coordZ_r", "malignancy"]],
    on=["seriesuid", "coordX_r", "coordY_r", "coordZ_r"],
    how="inner",
)
# convert malignancy scores to binary labels
merged["label"] = merged["malignancy"].apply(
    lambda s: 0 if int(s) in (1, 2) else (1 if int(s) in (4, 5) else np.nan)
)

annotations_df = merged.dropna(subset=["label"]).copy()
annotations_df["label"] = annotations_df["label"].astype(int)

print("Using malignancy mapping CSV:", MALIGNANCY_CSV_PATH)
print("Usable nodules after dropping score=3:", len(annotations_df))
print("Malignancy score counts:\n", annotations_df["malignancy"].value_counts().sort_index())
print("Label counts:\n", annotations_df["label"].value_counts().sort_index())


# Data transformation

imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

base_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
])

train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
])

val_transform = base_transform
test_transform = base_transform


# Dataset
class LungCancerDataset(Dataset):
    """PyTorch dataset for LUNA16-based lung nodule classification"""

    def __init__(
        self,
        luna_root,
        annotations_df,
        transform=None,
        patch_size=224,
        window_center=-600.0,
        window_width=1500.0,
        coords_in_mm=True,
        malignancy_col="malignancy",
    ):
        self.luna_root = Path(luna_root)
        self.annotations_df = annotations_df.reset_index(drop=True)
        self.transform = transform
        self.patch_size = int(patch_size)
        self.window_center = float(window_center)
        self.window_width = float(window_width)
        self.coords_in_mm = bool(coords_in_mm)
        self.malignancy_col = malignancy_col
        self.sitk = sitk

        subset_re = re.compile(r"subset\d+")
        self.series_to_mhd = {}

        for root_dir, _, files in os.walk(self.luna_root):
            root_l = str(root_dir).lower()
            if "seg-lungs" in root_l:
                continue
            if subset_re.search(root_l) is None:
                continue

            for fn in files:
                if fn.lower().endswith(".mhd"):
                    seriesuid = fn[:-4]
                    self.series_to_mhd[str(seriesuid)] = os.path.join(root_dir, fn)

        seriesuids = set(self.annotations_df["seriesuid"].astype(str).tolist())
        valid = seriesuids & set(self.series_to_mhd.keys())

        if not valid:
            raise FileNotFoundError(
                "No CT .mhd volumes found under subset directories. "
                "Check luna_root contents."
            )

        self.annotations_df = self.annotations_df[
            self.annotations_df["seriesuid"].astype(str).isin(valid)
        ].reset_index(drop=True)

        self._cache_seriesuid = None
        self._cache_volume = None
        self._cache_spacing = None
        self._cache_origin = None

    def __len__(self):
        return len(self.annotations_df)

    def _load_volume(self, seriesuid):
        """Load a CT volume and cache voxel array, spacing, and origin"""
        mhd_path = self.series_to_mhd[str(seriesuid)]
        img = self.sitk.ReadImage(mhd_path)
        volume = self.sitk.GetArrayFromImage(img).astype(np.float32)
        spacing = img.GetSpacing()
        origin = img.GetOrigin()

        self._cache_seriesuid = str(seriesuid)
        self._cache_volume = volume
        self._cache_spacing = spacing
        self._cache_origin = origin

    def _coords_to_voxel(self, coordX, coordY, coordZ):
        """convert annotaiton coordinates to voxel indices"""
        if self.coords_in_mm:
            ox, oy, oz = self._cache_origin
            sx, sy, sz = self._cache_spacing
            x = int(round((float(coordX) - ox) / sx))
            y = int(round((float(coordY) - oy) / sy))
            z = int(round((float(coordZ) - oz) / sz))
        else:
            x = int(round(float(coordX)))
            y = int(round(float(coordY)))
            z = int(round(float(coordZ)))

        return x, y, z

    def __getitem__(self, idx):
        row = self.annotations_df.iloc[idx]

        seriesuid = str(row["seriesuid"])
        score = int(row[self.malignancy_col])
        label = 0 if score in (1, 2) else 1

        if self._cache_seriesuid != seriesuid:
            self._load_volume(seriesuid)
        volume = self._cache_volume
        x_idx, y_idx, z_idx = self._coords_to_voxel(row["coordX"], row["coordY"], row["coordZ"])

        z_idx = max(0, min(int(round(z_idx)), volume.shape[0] - 1))
        x_idx = max(0, min(int(round(x_idx)), volume.shape[2] - 1))
        y_idx = max(0, min(int(round(y_idx)), volume.shape[1] - 1))

        slice2d = volume[z_idx]
        patch = crop_patch_with_padding(slice2d, x_idx, y_idx, self.patch_size)
        lower = self.window_center - self.window_width / 2.0
        upper = self.window_center + self.window_width / 2.0
        patch = np.clip(patch, lower, upper)
        patch = (patch - lower) / max(upper - lower, 1e-6)
        patch_u8 = (patch * 255.0).astype(np.uint8)

        image = Image.fromarray(patch_u8, mode="L")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


# Model
class LungResNet50(nn.Module):
    """ResNet50-based binary classifier for lung nodule malignancy"""
    def __init__(self, num_classes=2, freeze_backbone=False):
        super().__init__()
        # Load weights
        weights = ResNet50_Weights.DEFAULT
        self.model = models.resnet50(weights=weights)
        # Don't freeze pretrained backbone parameters
        if freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False

        in_features = self.model.fc.in_features

        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes)
        )

        for param in self.model.fc.parameters():
            param.requires_grad = True

    def forward(self, x):
        """Forward pass through ResNet50 classifier"""
        return self.model(x)


# Device, choose GPU, otherwise revert to cpu

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pin_memory = torch.cuda.is_available()

print("torch version:", torch.__version__)
print("cuda available:", torch.cuda.is_available())

if device.type == "cuda":
    print("Using GPU:", torch.cuda.get_device_name(0))
else:
    print("Using CPU")


# Base dataset for splitting
base_dataset = LungCancerDataset(
    luna_root=luna_root,
    annotations_df=annotations_df,
    transform=val_transform,
    patch_size=patch_size,
    window_center=window_center,
    window_width=window_width,
    malignancy_col="malignancy",
)

series_meta = base_dataset.annotations_df.groupby("seriesuid")["label"].max().astype(int)
seriesuids = series_meta.index.astype(str).to_numpy()
series_labels = series_meta.to_numpy()



# Repeated Split Experiment
all_results = []
# Track best split by ROC-AUC for Grad-CAM generation
best_overall_auc = -1.0
best_overall_info = None

# Execute training/validation/test split across multiple seeds
for split_seed in split_seeds[:n_repeats]:
    print("\n" + "=" * 80)
    print(f"RUNNING SPLIT SEED: {split_seed}")
    print("=" * 80)

    set_all_seeds(split_seed)

    split_dir = REPEATED_RUNS_DIR / f"split_seed_{split_seed}"
    split_dir.mkdir(parents=True, exist_ok=True)

    model_save_path = split_dir / f"resnet50_luna16_best_seed_{split_seed}.pth"
    split_summary_path = split_dir / f"resnet50_luna16_split_summary_seed_{split_seed}.csv"
    metrics_path = split_dir / f"resnet50_luna16_test_metrics_seed_{split_seed}.csv"
    loss_plot_path = split_dir / f"resnet50_luna16_loss_curve_seed_{split_seed}.png"
    roc_plot_path = split_dir / f"resnet50_luna16_roc_curve_seed_{split_seed}.png"
    pr_plot_path = split_dir / f"resnet50_luna16_pr_curve_seed_{split_seed}.png"

    rng = np.random.default_rng(split_seed)

    series_by_class = {
        0: seriesuids[series_labels == 0].copy(),
        1: seriesuids[series_labels == 1].copy(),
    }

    for cls in [0, 1]:
        rng.shuffle(series_by_class[cls])

    train_series, val_series, test_series = [], [], []
    # Allocate each class into train/val/test
    for cls in [0, 1]:
        cls_series = series_by_class[cls]
        n_cls = len(cls_series)
        n_train = int(n_cls * train_ratio)
        n_val = int(n_cls * val_ratio)

        train_series.extend(cls_series[:n_train].tolist())
        val_series.extend(cls_series[n_train:n_train + n_val].tolist())
        test_series.extend(cls_series[n_train + n_val:].tolist())

    train_series = set(map(str, train_series))
    val_series = set(map(str, val_series))
    test_series = set(map(str, test_series))

    row_series = base_dataset.annotations_df["seriesuid"].astype(str).values

    train_indices = np.where(np.isin(row_series, list(train_series)))[0].tolist()
    val_indices = np.where(np.isin(row_series, list(val_series)))[0].tolist()
    test_indices = np.where(np.isin(row_series, list(test_series)))[0].tolist()
    # ensure every sample was only assigned once
    assert len(train_indices) + len(val_indices) + len(test_indices) == len(base_dataset)
    # Create full datasets with transforms for each split
    train_dataset_full = LungCancerDataset(
        luna_root=luna_root,
        annotations_df=annotations_df,
        transform=train_transform,
        patch_size=patch_size,
        window_center=window_center,
        window_width=window_width,
        malignancy_col="malignancy",
    )

    val_dataset_full = LungCancerDataset(
        luna_root=luna_root,
        annotations_df=annotations_df,
        transform=val_transform,
        patch_size=patch_size,
        window_center=window_center,
        window_width=window_width,
        malignancy_col="malignancy",
    )

    test_dataset_full = LungCancerDataset(
        luna_root=luna_root,
        annotations_df=annotations_df,
        transform=test_transform,
        patch_size=patch_size,
        window_center=window_center,
        window_width=window_width,
        malignancy_col="malignancy",
    )

    train_dataset = Subset(train_dataset_full, train_indices)
    val_dataset = Subset(val_dataset_full, val_indices)
    test_dataset = Subset(test_dataset_full, test_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    print("Split sizes:", {
        "train": len(train_dataset),
        "val": len(val_dataset),
        "test": len(test_dataset),
    })
    # Save class counts per split to csv
    split_rows = []
    for name, subset_ds in [("train", train_dataset), ("val", val_dataset), ("test", test_dataset)]:
        split_labels = subset_ds.dataset.annotations_df.iloc[subset_ds.indices]["label"].astype(int).values
        unique, counts = np.unique(split_labels, return_counts=True)
        dist = {int(u): int(c) for u, c in zip(unique, counts)}
        print(name, "label distribution:", dist)
        split_rows.append({
            "split": name,
            "n_samples": len(subset_ds),
            "n_benign": int(dist.get(0, 0)),
            "n_malignant": int(dist.get(1, 0)),
        })

    pd.DataFrame(split_rows).to_csv(split_summary_path, index=False)

    model = LungResNet50(num_classes=2, freeze_backbone=False).to(device)

    train_labels = train_dataset.dataset.annotations_df.iloc[train_dataset.indices]["label"].astype(int).values
    class_counts = np.bincount(train_labels, minlength=2).astype(np.float32)
    base_weights = class_counts.sum() / (2.0 * np.maximum(class_counts, 1.0))

    class_weights = base_weights.copy()
    class_weights[1] *= malignant_weight_boost

    class_weights_t = torch.tensor(class_weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_t)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

    best_macro_f1 = -1.0
    best_val_acc = -1.0
    best_model_wts = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    patience_counter = 0

    train_losses = []
    val_losses = []
    completed_epochs = []

# Training Loop
    for epoch in range(epochs):
        model.train()

        running_loss = 0.0
        running_correct = 0
        running_total = 0

        train_bar = tqdm(train_loader, desc=f"Seed {split_seed} Epoch {epoch + 1}/{epochs} [train]", leave=False)

        for images, labels in train_bar:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, non_blocking=(device.type == "cuda"))

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            preds = outputs.argmax(dim=1)
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

        train_loss = running_loss / max(len(train_loader), 1)
        train_acc = 100.0 * running_correct / max(running_total, 1)

        model.eval()

        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        tp = tn = fp = fn = 0

        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Seed {split_seed} Epoch {epoch + 1}/{epochs} [val]", leave=False)

            for images, labels in val_bar:
                images = images.to(device, non_blocking=(device.type == "cuda"))
                labels = labels.to(device, non_blocking=(device.type == "cuda"))

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item()

                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

                tp += ((preds == 1) & (labels == 1)).sum().item()
                tn += ((preds == 0) & (labels == 0)).sum().item()
                fp += ((preds == 1) & (labels == 0)).sum().item()
                fn += ((preds == 0) & (labels == 1)).sum().item()

        val_loss = val_running_loss / max(len(val_loader), 1)
        val_acc = 100.0 * val_correct / max(val_total, 1)

        precision_m = tp / max(tp + fp, 1)
        recall_m = tp / max(tp + fn, 1)
        f1_m = 2 * precision_m * recall_m / max(precision_m + recall_m, 1e-12)

        precision_b = tn / max(tn + fn, 1)
        recall_b = tn / max(tn + fp, 1)
        f1_b = 2 * precision_b * recall_b / max(precision_b + recall_b, 1e-12)

        macro_f1 = 0.5 * (f1_m + f1_b)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        completed_epochs.append(epoch + 1)

        print(
            f"Seed {split_seed} Epoch {epoch + 1}/{epochs}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.2f}% | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.2f}% | "
            f"macro_f1={macro_f1:.4f}"
        )

        if macro_f1 > best_macro_f1 + min_delta:
            best_macro_f1 = float(macro_f1)
            best_val_acc = float(val_acc)
            best_model_wts = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}. Best macro_f1={best_macro_f1:.4f}")
                break
    # save loss curve
    save_loss_curve(completed_epochs, train_losses, val_losses, loss_plot_path)
    print("Saved loss curve to:", loss_plot_path)

    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), model_save_path)
    print("Saved best model to:", model_save_path)
    # validation threshold tuning
    model.eval()

    val_probs = []
    val_targets = []
    val_running_loss = 0.0

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc=f"Seed {split_seed} [val-threshold-tune]", leave=False):
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, non_blocking=(device.type == "cuda"))

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_running_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)[:, 1]

            val_probs.append(probs.detach().cpu().numpy())
            val_targets.append(labels.detach().cpu().numpy())

    val_probs = np.concatenate(val_probs, axis=0)
    val_targets = np.concatenate(val_targets, axis=0).astype(np.int32)
    val_loss = val_running_loss / max(len(val_loader), 1)

    candidate = None
    candidate_thr = None
    # choose the lowest threshold that meets precision standard, preferring higher recall if tied
    for thr in threshold_grid:
        m = metrics_from_probs(val_targets, val_probs, thr)

        if m["precision_m"] >= precision_floor:
            if (candidate is None) or (thr < candidate_thr) or (
                abs(thr - candidate_thr) < 1e-12 and m["recall_m"] > candidate["recall_m"]
            ):
                candidate = m
                candidate_thr = float(thr)
    # fall back to F2 score if no candidates meet the threshold
    if candidate is None:
        best = None
        best_thr = 0.5
        for thr in threshold_grid:
            m = metrics_from_probs(val_targets, val_probs, thr)
            if (best is None) or (m["f2_m"] > best["f2_m"]):
                best = m
                best_thr = float(thr)

        best_val_m = best
        print(f"No threshold met precision floor {precision_floor:.2f}; fallback to best F2 threshold.")
    else:
        best_thr = candidate_thr
        best_val_m = candidate

    print(
        f"Chosen validation threshold={best_thr:.3f} | "
        f"val_loss={val_loss:.4f} | "
        f"val_acc={100 * best_val_m['acc']:.2f}% | "
        f"precision_m={best_val_m['precision_m']:.4f}, "
        f"recall_m={best_val_m['recall_m']:.4f}, "
        f"f1_m={best_val_m['f1_m']:.4f}, "
        f"macro_f1={best_val_m['macro_f1']:.4f}"
    )
# Test evaluation
    test_probs = []
    test_targets = []
    test_running_loss = 0.0

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f"Seed {split_seed} [test]", leave=False):
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, non_blocking=(device.type == "cuda"))

            outputs = model(images)
            loss = criterion(outputs, labels)

            test_running_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)[:, 1]

            test_probs.append(probs.detach().cpu().numpy())
            test_targets.append(labels.detach().cpu().numpy())

    test_probs = np.concatenate(test_probs, axis=0)
    test_targets = np.concatenate(test_targets, axis=0).astype(np.int32)

    test_loss = test_running_loss / max(len(test_loader), 1)
    test_m = metrics_from_probs(test_targets, test_probs, best_thr)

    auc_roc = save_roc_curve(test_targets, test_probs, roc_plot_path, split_seed)
    ap_score = save_pr_curve(test_targets, test_probs, pr_plot_path, split_seed)

    print(f"Saved ROC curve to: {roc_plot_path}")
    print(f"Saved PR curve to: {pr_plot_path}")
# collect output metrics
    split_result = {
        "split_seed": split_seed,
        "threshold": best_thr,
        "test_loss": test_loss,
        "accuracy": test_m["acc"],
        "auc_roc": auc_roc,
        "average_precision": ap_score,
        "precision_m": test_m["precision_m"],
        "recall_m": test_m["recall_m"],
        "sensitivity": test_m["sensitivity"],
        "specificity": test_m["specificity"],
        "npv": test_m["npv"],
        "f1_m": test_m["f1_m"],
        "f2_m": test_m["f2_m"],
        "f1_b": test_m["f1_b"],
        "macro_f1": test_m["macro_f1"],
        "tn": test_m["tn"],
        "fp": test_m["fp"],
        "fn": test_m["fn"],
        "tp": test_m["tp"],
        "model_path": str(model_save_path),
        "loss_curve_path": str(loss_plot_path),
        "roc_curve_path": str(roc_plot_path),
        "pr_curve_path": str(pr_plot_path),
        "split_dir": str(split_dir),
    }

    pd.DataFrame([split_result]).to_csv(metrics_path, index=False)
    all_results.append(split_result)

    print(
        f"Test (thr={best_thr:.3f}): "
        f"acc={100 * test_m['acc']:.2f}%, loss={test_loss:.4f}, "
        f"AUC={auc_roc:.4f}, AP={ap_score:.4f}, "
        f"precision={test_m['precision_m']:.4f}, "
        f"recall={test_m['recall_m']:.4f}, "
        f"specificity={test_m['specificity']:.4f}, "
        f"f1={test_m['f1_m']:.4f}"
    )

    print("Confusion matrix:")
    print(f"TN={test_m['tn']} FP={test_m['fp']}")
    print(f"FN={test_m['fn']} TP={test_m['tp']}")

    if auc_roc > best_overall_auc:
        best_overall_auc = auc_roc
        best_overall_info = {
            "split_seed": split_seed,
            "threshold": best_thr,
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "test_dataset": test_dataset,
            "test_probs": test_probs.copy(),
            "test_targets": test_targets.copy(),
            "split_dir": split_dir,
            "model_path": model_save_path,
        }

combined_results_df = pd.DataFrame(all_results).sort_values("auc_roc", ascending=False)
combined_results_df.to_csv(COMBINED_RESULTS_PATH, index=False)

print("\nSaved combined repeated split results to:", COMBINED_RESULTS_PATH)
print("\nTop splits by AUC:")
print(combined_results_df[["split_seed", "auc_roc", "average_precision", "f1_m", "accuracy"]].head())



# Grad-Cam only for best split by AUC

if best_overall_info is None:
    raise RuntimeError("No best split was recorded. Cannot generate Grad-CAM outputs.")

print("\n" + "=" * 80)
print("GENERATING GRAD-CAM FOR BEST SPLIT ONLY")
print("=" * 80)
print(f"Best split seed: {best_overall_info['split_seed']}")
print(f"Best split AUC: {best_overall_auc:.4f}")

best_model = LungResNet50(num_classes=2, freeze_backbone=False).to(device)
best_model.load_state_dict(best_overall_info["model_state_dict"])
best_model.eval()

best_test_dataset = best_overall_info["test_dataset"]
best_thr = best_overall_info["threshold"]
best_split_seed = best_overall_info["split_seed"]

target_layer = best_model.model.layer4[-1]
gradcam = GradCAM(model=best_model, target_layer=target_layer)
# Keep at most 2 examples for benign and malignant prediction respectively
selected_examples = {
    0: [],
    1: [],
}

gradcam_rows = []
# Iterate over best-split test examples and save Grad-CAM overlays
for local_idx in tqdm(range(len(best_test_dataset)), desc="[best-split-gradcam-select]"):
    image_tensor, true_label_tensor = best_test_dataset[local_idx]
    true_label = int(true_label_tensor.item())

    input_tensor = image_tensor.unsqueeze(0).to(device)
    input_tensor.requires_grad_(True)
    output = best_model(input_tensor)
    probs = torch.softmax(output, dim=1)[0]
    prob_malignant = float(probs[1].detach().cpu().item())
    pred_label = int(prob_malignant >= best_thr)
    pred_class_name = "malignant" if pred_label == 1 else "benign"
    true_class_name = "malignant" if true_label == 1 else "benign"

    if len(selected_examples[pred_label]) >= 2:
        continue

    cam = gradcam.generate(input_tensor=input_tensor, class_idx=pred_label)
    display_img = tensor_to_display_image(image_tensor)

    original_df_idx = best_test_dataset.indices[local_idx]
    row = best_test_dataset.dataset.annotations_df.iloc[original_df_idx]

    seriesuid_safe = str(row["seriesuid"]).replace("/", "_")
    save_name = (
        f"bestsplit_seed-{best_split_seed}_pred-{pred_class_name}_true-{true_class_name}_"
        f"probM-{prob_malignant:.3f}_idx-{local_idx}_{seriesuid_safe}.png"
    )
    save_path = BEST_SPLIT_GRADCAM_DIR / save_name

    title = (
        f"Best Split Grad-CAM | Seed: {best_split_seed} | Pred: {pred_class_name} | "
        f"True: {true_class_name} | P(malignant)={prob_malignant:.3f}"
    )

    save_gradcam_overlay(
        display_img=display_img,
        cam=cam,
        save_path=save_path,
        title=title
    )

    selected_examples[pred_label].append(save_path)
    # store gradcam metadata
    gradcam_rows.append({
        "best_split_seed": best_split_seed,
        "best_split_auc": best_overall_auc,
        "threshold": best_thr,
        "local_test_index": local_idx,
        "original_dataset_index": original_df_idx,
        "seriesuid": row["seriesuid"],
        "coordX": row["coordX"],
        "coordY": row["coordY"],
        "coordZ": row["coordZ"],
        "malignancy_score": row["malignancy"],
        "true_label": true_label,
        "true_class": true_class_name,
        "pred_label": pred_label,
        "pred_class": pred_class_name,
        "prob_malignant": prob_malignant,
        "gradcam_file": str(save_path),
    })

    print("Saved Grad-CAM:", save_path)

    if len(selected_examples[0]) >= 2 and len(selected_examples[1]) >= 2:
        break
# remove hooks
gradcam.close()

if len(selected_examples[0]) < 2:
    print(f"Warning: Only found {len(selected_examples[0])} predicted benign examples for best split.")

if len(selected_examples[1]) < 2:
    print(f"Warning: Only found {len(selected_examples[1])} predicted malignant examples for best split.")
# save metadata for heatmaps
gradcam_df = pd.DataFrame(gradcam_rows)
gradcam_df.to_csv(BEST_SPLIT_GRADCAM_SUMMARY_PATH, index=False)

print("\nSaved best split Grad-CAM summary to:", BEST_SPLIT_GRADCAM_SUMMARY_PATH)
print("Saved best split Grad-CAM heatmaps in:", BEST_SPLIT_GRADCAM_DIR)

print("\nFINAL OUTPUTS:")
print("Combined repeated split results:", COMBINED_RESULTS_PATH)
print("Best split Grad-CAM directory:", BEST_SPLIT_GRADCAM_DIR)
print("Best split Grad-CAM summary:", BEST_SPLIT_GRADCAM_SUMMARY_PATH)
