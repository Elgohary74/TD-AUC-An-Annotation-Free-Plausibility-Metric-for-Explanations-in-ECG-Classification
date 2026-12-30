"""CLI entry point to run the reviewer-revision analyses on an existing run directory.

Examples:
  # Zero-retraining re-analyses only (CPU, ~1-2 min):
  python scripts/run_revision_suite.py --run-root /content/drive/MyDrive/lcp_runs --data-dir /content/local_data

  # Also run targeted GPU checks (2x2 deletion ablation with 20 random orders,
  # multi-init MI-only sanity check, KernelSHAP/LIME convergence study):
  python scripts/run_revision_suite.py --run-root /content/drive/MyDrive/lcp_runs --data-dir /content/local_data --run-gpu-checks
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import ECGData
from src.models import MODEL_NAMES, TORCH_MODELS
from src.revision_analysis import run_all_zero_retraining_analyses
from src.xai import run_faithfulness_ablation, run_perturbation_convergence, run_sanity


def main():
    ap = argparse.ArgumentParser(description='Run TD-AUC reviewer-revision analyses.')
    ap.add_argument('--run-root', required=True, help='Path to existing run_root containing trained models and xai/.')
    ap.add_argument('--data-dir', required=True, help='Path to prepared PTB-XL directory (X.npy, Y.npy, meta.csv).')
    ap.add_argument('--raw-meta-csv', default=None, help='Optional original ptbxl_processed_metadata.csv for age/sex/noise audit.')
    ap.add_argument('--out-dir', default=None, help='Output directory (defaults to <run-root>/revision_analysis).')
    ap.add_argument('--run-gpu-checks', action='store_true', help='Also run 2x2 deletion ablation, multi-init sanity, and convergence check.')
    ap.add_argument('--del-rand', type=int, default=20, help='Number of random lead orders for 2x2 deletion ablation.')
    ap.add_argument('--sanity-inits', type=int, default=5, help='Number of random initialisations for sanity check.')
    ap.add_argument('--conv-models', nargs='+', default=['tcn', 'sa_transformer_ae'], help='Models for KernelSHAP/LIME convergence check.')
    args = ap.parse_args()

    data = ECGData(args.data_dir, load_signals=True)

    if args.run_gpu_checks:
        print('=== Running 2x2 lead-deletion ablation (n_rand=%d) ===' % args.del_rand)
        for m in MODEL_NAMES:
            for s in (0, 1, 2):
                run_faithfulness_ablation(m, data, args.run_root, seed=s, n_rand=args.del_rand)

        print('=== Running multi-init MI-only sanity check (n_inits=%d) ===' % args.sanity_inits)
        for m in TORCH_MODELS:
            run_sanity(m, data, args.run_root, seed=0, n_inits=args.sanity_inits, mi_only=True)

        print('=== Running KernelSHAP/LIME sample-budget convergence check ===')
        for m in args.conv_models:
            run_perturbation_convergence(m, data, args.run_root, seed=0)

    print('=== Running zero-retraining statistical & sensitivity analyses ===')
    run_all_zero_retraining_analyses(
        args.run_root, data, raw_meta_csv=args.raw_meta_csv, out_dir=args.out_dir
    )


if __name__ == '__main__':
    main()
