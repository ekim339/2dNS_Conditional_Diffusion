"""Continue a cfgConditional checkpoint with Kolmogorov physics loss.

Edit paths/runtime settings below and training defaults in
``PIDM/model.py::DiffusionConfig``, then run:

    python PIDM/train_extend.py

The source checkpoint is never overwritten because it is loaded from the
``pure_diffusion`` subdirectory. New ``conditional.pt`` and ``best.pt`` files
are written to CHECKPOINT_OUTPUT_DIR, while MLflow data is written to
MLFLOW_DIR.
"""

from pathlib import Path

import numpy as np

try:
    from .model import run_training_resume
except ImportError:  # Direct execution: python PIDM/train_extend.py
    from model import run_training_resume


# =============================================================================
# PATH AND RUNTIME SETTINGS
# =============================================================================

# Final-epoch checkpoint produced by ddpm_sparse_cfg/cfgConditional.py. Do not
# use best.pt here: it can represent an earlier epoch and break the epoch-30
# data-loss handoff comparison.
CHECKPOINT_PATH = Path(
    "/content/drive/MyDrive/Lab/CondDiff/pure_diffusion1/conditional.pt"
)

# Use the exact same ordered array that was passed to cfgConditional.py. The
# epoch-0 handoff check will stop before training if this data does not reproduce
# the data_loss stored in the source checkpoint.
DATA_PATH = Path(
    "/content/drive/MyDrive/Lab/CondDiff/NSE_Data_new.npy"
)

# Continued-training checkpoints and MLflow data are stored separately.
CHECKPOINT_OUTPUT_DIR = Path("/content/drive/MyDrive/Lab/CondDiff")
MLFLOW_DIR = Path("/content/drive/MyDrive/Lab/CondDiff/mlruns")

SEED = 0
RESTORE_OPTIMIZER = True

# Starts a new MLflow run by default. Set this to an existing run ID only when
# that run lives under MLFLOW_DIR and you intentionally want to append.
MLFLOW_RUN_ID = None
EPOCH_OFFSET = None

def main() -> None:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            "Set CHECKPOINT_PATH in train_extend.py to a cfgConditional.py "
            f"checkpoint. Current value: {CHECKPOINT_PATH}"
        )
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            "Set DATA_PATH in train_extend.py to the physical-space Kolmogorov "
            f"vorticity array. Current value: {DATA_PATH}"
        )
    # Copy-on-write mmap avoids loading the full trajectory into RAM while also
    # giving torch a writable NumPy view without modifying the source file.
    data = np.load(DATA_PATH, mmap_mode="c")
    if data.ndim != 3 or data.shape[1:] != (64, 64):
        raise ValueError(f"Expected data shape (N,64,64), got {data.shape}")
    if np.iscomplexobj(data):
        raise ValueError("Expected real physical-space vorticity, got complex data")

    print(f"Checkpoint:        {CHECKPOINT_PATH.resolve()}")
    print(f"Data:              {DATA_PATH.resolve()} {data.shape} {data.dtype}")
    print(f"Checkpoint output: {CHECKPOINT_OUTPUT_DIR.resolve()}")
    print(f"MLflow directory:  {MLFLOW_DIR.resolve()}")
    print("Training defaults: DiffusionConfig in PIDM/model.py")

    best_path, stats, cfg = run_training_resume(
        data=data,
        ckpt_path=str(CHECKPOINT_PATH),
        out_dir=str(CHECKPOINT_OUTPUT_DIR),
        mlflow_dir=str(MLFLOW_DIR),
        mlflow_run_id=MLFLOW_RUN_ID,
        seed=SEED,
        epoch_offset=EPOCH_OFFSET,
        restore_optimizer=RESTORE_OPTIMIZER,
    )

    print(f"Finished. Best extended checkpoint: {best_path}")
    print(f"Normalization mean/std: {stats}")
    print(f"Continuation config: {cfg}")


if __name__ == "__main__":
    main()
