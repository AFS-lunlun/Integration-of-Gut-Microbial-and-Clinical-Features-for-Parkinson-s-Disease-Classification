"""Kolmogorov–Arnold network helpers (MultKAN / pykan)."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def _require_kan():
    try:
        import torch
        from kan import MultKAN
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pykan and torch are required for KAN analyses. "
            "Install with: pip install torch pykan"
        ) from exc
    return torch, MultKAN


@contextmanager
def _chdir(path: Path):
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=float)
    return 1.0 / (1.0 + np.exp(-logits))


def train_multikan_15(
    X_train: np.ndarray,
    y_train: np.ndarray,
    steps: int = 100,
    grid: int = 3,
    k: int = 3,
    lamb: float = 0.001,
    seed: int = 0,
    work_dir: Path | str | None = None,
    opt: str = "LBFGS",
):
    """Train a 15 → 1 → 1 MultKAN, matching manuscript width/grid/λ settings.

    Parameters
    ----------
    work_dir :
        Directory used as the process cwd during fitting so pykan writes its
        automatic ``model/`` checkpoint under a repo-relative outputs folder.
    opt :
        Optimiser name: ``LBFGS`` (manuscript default) or ``Adam``.
    """
    torch, MultKAN = _require_kan()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    if X_train.shape[1] != 15:
        raise ValueError(f"Expected 15 features, got {X_train.shape[1]}.")
    if opt not in {"LBFGS", "Adam"}:
        raise ValueError("opt must be 'LBFGS' or 'Adam'.")

    dataset = {
        "train_input": torch.tensor(X_train, dtype=torch.float32),
        "train_label": torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32),
        "test_input": torch.tensor(X_train, dtype=torch.float32),
        "test_label": torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32),
    }

    model = MultKAN(width=[15, 1, 1], grid=grid, k=k, seed=seed)
    if hasattr(model, "input_norm"):
        model.input_norm = False

    target = Path(work_dir) if work_dir is not None else Path.cwd()
    target.mkdir(parents=True, exist_ok=True)
    # pykan writes checkpoints under ./model relative to cwd
    (target / "model").mkdir(parents=True, exist_ok=True)

    fit_kwargs = {
        "opt": opt,
        "steps": steps,
        "lamb": lamb,
        "loss_fn": torch.nn.BCEWithLogitsLoss(),
        "update_grid": False,
    }
    if opt == "Adam":
        fit_kwargs["lr"] = 0.001

    with _chdir(target):
        model.ckpt_path = "./model"
        model.fit(dataset, **fit_kwargs)
    return model


def score_multikan(model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sigmoid probabilities and raw logits."""
    torch, _ = _require_kan()
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32)).squeeze(-1)
        logits_np = logits.detach().cpu().numpy().reshape(-1)
    return sigmoid(logits_np), logits_np


def save_kan_checkpoint(model, out_dir: Path | str, tag: str = "kan15") -> Path:
    """Save a portable state_dict; avoid writing outside ``out_dir``."""
    torch, _ = _require_kan()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / f"{tag}_state.pt"
    torch.save(model.state_dict(), state_path)
    return state_path
