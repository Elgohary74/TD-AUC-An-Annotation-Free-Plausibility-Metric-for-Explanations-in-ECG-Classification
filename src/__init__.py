"""TD-AUC: Plausibility and Faithfulness Evaluation for 12-Lead ECG Explanations."""

from .data import CLASSES, LEADS, FS, TERRITORIES, ECGData, prepare_data, copy_local
from .models import MODEL_NAMES, TORCH_MODELS, DISPLAY_NAMES, ORIGIN, DEEPLIFT_FALLBACK_MODELS, build_model, train_config
from .metrics import sigmoid, auc_safe, macro_auc, bootstrap_ci, multi_seed_bootstrap_ci, classification_report
from .xai import XAI_CFG, METHOD_ORDER, METHOD_DISPLAY, METHOD_FAMILY, methods_for

__all__ = [
    "CLASSES", "LEADS", "FS", "TERRITORIES", "ECGData", "prepare_data", "copy_local",
    "MODEL_NAMES", "TORCH_MODELS", "DISPLAY_NAMES", "ORIGIN", "DEEPLIFT_FALLBACK_MODELS",
    "build_model", "train_config",
    "sigmoid", "auc_safe", "macro_auc", "bootstrap_ci", "multi_seed_bootstrap_ci", "classification_report",
    "XAI_CFG", "METHOD_ORDER", "METHOD_DISPLAY", "METHOD_FAMILY", "methods_for",
]
