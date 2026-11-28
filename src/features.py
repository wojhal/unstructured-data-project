"""Dense text embedding generation with CUDA/MPS/CPU auto-detection and per-model disk caching.

Covers T7 (feat/au-embeddings):
- Exact signature: embed_corpus(texts, model_name='all-MiniLM-L6-v2', device=None, ...)
- Auto-detects cuda -> mps -> cpu.
- Outputs L2-normalized float32 embeddings.
- Caches as `embeddings_<model>.npy` and saves aligned document IDs as `embeddings_<model>_ids.npy`.
- Supports chunked checkpointing for resilient Google Colab / Kaggle GPU runs.
"""

from __future__ import annotations

import argparse
import re
import shutil
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

DEFAULT_MODEL = "all-MiniLM-L6-v2"
DEFAULT_CACHE_DIR = Path("data/interim/embeddings")
DEFAULT_DATA_PARQUET = Path("data/interim/arxiv_cs_lg_2018.parquet")
DEFAULT_SPLIT_CSV = Path("data/splits/split_ids.csv")


def get_device(device: str | None = None) -> str:
    """Resolve PyTorch device with priority: cuda -> mps -> cpu.

    Args:
        device: Explicit device ('cuda', 'mps', 'cpu', 'cuda:0') or None/'auto' for auto-detection.

    Returns:
        Normalized PyTorch device string.
    """
    import torch

    if device is None or device.lower() == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    requested = device.lower()
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device '{device}', but CUDA is not available.")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("Requested device 'mps', but Apple MPS is not available.")
    if requested not in {"cpu", "mps"} and not requested.startswith("cuda"):
        raise ValueError(
            f"Unsupported device '{device}'. Use 'cuda', 'mps', 'cpu', or 'auto'."
        )
    return requested


def sanitize_model_name(model_name: str) -> str:
    """Convert a Hugging Face / SentenceTransformer model name into a safe filename slug."""
    slug = model_name.strip().split("/")[-1]
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", slug)


def get_cache_paths(
    model_name: str = DEFAULT_MODEL,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    cache_tag: str | None = None,
) -> tuple[Path, Path]:
    """Return paths for `embeddings_<model>.npy` and `embeddings_<model>_ids.npy`."""
    cache_dir = Path(cache_dir)
    slug = sanitize_model_name(model_name)
    stem = f"embeddings_{slug}_{cache_tag}" if cache_tag else f"embeddings_{slug}"
    return cache_dir / f"{stem}.npy", cache_dir / f"{stem}_ids.npy"


def _save_ids(ids: Sequence[str], ids_path: Path) -> None:
    """Save document IDs as a plain Unicode NumPy array (no pickle needed on load)."""
    ids_arr = np.asarray([str(x) for x in ids], dtype=str)
    ids_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(ids_path, ids_arr)


def load_cached_embeddings(
    model_name: str = DEFAULT_MODEL,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    cache_tag: str | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load cached embeddings and their aligned ID array (if present).

    Returns:
        Tuple of (embeddings float32 array, ids str array or None if ids file is absent).
    """
    npy_path, ids_path = get_cache_paths(
        model_name=model_name, cache_dir=cache_dir, cache_tag=cache_tag
    )
    if not npy_path.exists():
        raise FileNotFoundError(
            f"Cached embeddings not found at '{npy_path}'. "
            "Run `python -m src.features` or download them from the shared Drive."
        )

    embeddings = np.load(npy_path).astype(np.float32, copy=False)
    ids: np.ndarray | None = None
    if ids_path.exists():
        ids = np.load(ids_path, allow_pickle=False).astype(str)
        if len(ids) != embeddings.shape[0]:
            raise ValueError(
                f"Length mismatch between '{npy_path}' ({embeddings.shape[0]:,}) "
                f"and '{ids_path}' ({len(ids):,})."
            )
    return embeddings, ids


def embed_corpus(
    texts: Sequence[str] | Iterable[str],
    model_name: str = DEFAULT_MODEL,
    device: str | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    cache_tag: str | None = None,
    ids: Sequence[str] | None = None,
    batch_size: int = 128,
    chunk_size: int | None = 25_000,
    force_recompute: bool = False,
) -> np.ndarray:
    """Encode a corpus of texts into L2-normalized float32 vectors with per-model caching.

    - Device auto-detection order: cuda -> mps -> cpu.
    - Output is always float32 and L2-normalized (unit Euclidean norm per row).
    - Caches embeddings to `<cache_dir>/embeddings_<model>.npy`.
    - When `ids` are provided, saves aligned IDs to `<cache_dir>/embeddings_<model>_ids.npy`
      and verifies exact row-order match on subsequent cache loads.

    Args:
        texts: Sequence/iterable of cleaned abstract strings.
        model_name: SentenceTransformer model name (default: 'all-MiniLM-L6-v2').
        device: 'cuda', 'mps', 'cpu', or None/'auto' for automatic selection.
        cache_dir: Directory for cached `.npy` files (default: 'data/interim/embeddings').
        cache_tag: Optional suffix (e.g., 'sample_5k') if caching a subset separately.
        ids: Optional document IDs matching the exact row order of `texts`.
        batch_size: Encoding batch size (default: 128; 256-512 works well on Colab T4 GPU).
        chunk_size: If set and len(texts) > chunk_size, checkpoints chunks to disk so
            interrupted Colab/Kaggle GPU runs can resume without restarting.
        force_recompute: Ignore existing cache and recompute embeddings from scratch.

    Returns:
        NumPy float32 array of shape (len(texts), embedding_dim), L2-normalized.
    """
    text_list = [str(t) for t in texts]
    n_docs = len(text_list)
    if n_docs == 0:
        raise ValueError("Cannot embed an empty corpus.")

    ids_list: list[str] | None = None
    if ids is not None:
        ids_list = [str(x) for x in ids]
        if len(ids_list) != n_docs:
            raise ValueError(f"Length mismatch: len(ids)={len(ids_list)} != len(texts)={n_docs}.")

    npy_path, ids_path = get_cache_paths(
        model_name=model_name, cache_dir=cache_dir, cache_tag=cache_tag
    )

    # 1. Load from cache if present and verified
    if npy_path.exists() and not force_recompute:
        embeddings = np.load(npy_path).astype(np.float32, copy=False)
        if embeddings.shape[0] != n_docs:
            raise ValueError(
                f"Cached embeddings at '{npy_path}' have {embeddings.shape[0]:,} rows, "
                f"but current corpus has {n_docs:,} rows. Use `cache_tag` or `force_recompute=True`."
            )
        if ids_list is not None:
            if ids_path.exists():
                cached_ids = np.load(ids_path, allow_pickle=False).astype(str)
                if len(cached_ids) != n_docs or not np.array_equal(cached_ids, np.asarray(ids_list, dtype=str)):
                    raise ValueError(
                        f"ID order mismatch between '{ids_path}' and provided `ids`. "
                        "Ensure DataFrame is aligned with load_with_splits() or recompute."
                    )
            else:
                _save_ids(ids_list, ids_path)
                print(f"[features] Saved missing ID sidecar -> {ids_path}")
        print(f"[features] Loaded cached embeddings {embeddings.shape} ({embeddings.dtype}) from {npy_path}")
        return embeddings

    # 2. Compute embeddings on resolved device
    from sentence_transformers import SentenceTransformer

    resolved_device = get_device(device)
    print(f"[features] Loading '{model_name}' on {resolved_device.upper()} for {n_docs:,} texts...")
    st_model = SentenceTransformer(model_name, device=resolved_device)

    npy_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if chunk_size is not None and n_docs > chunk_size:
        chunk_dir = npy_path.parent / f".chunks_{npy_path.stem}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        n_chunks = (n_docs + chunk_size - 1) // chunk_size
        chunk_arrays: list[np.ndarray] = []

        for chunk_idx in range(n_chunks):
            start = chunk_idx * chunk_size
            end = min(start + chunk_size, n_docs)
            chunk_file = chunk_dir / f"chunk_{chunk_idx:04d}_{start}_{end}.npy"

            if chunk_file.exists() and not force_recompute:
                arr = np.load(chunk_file).astype(np.float32, copy=False)
                print(f"[features] Resumed chunk {chunk_idx + 1}/{n_chunks} ({start:,}:{end:,})")
            else:
                print(f"[features] Encoding chunk {chunk_idx + 1}/{n_chunks} ({start:,}:{end:,})...")
                arr = st_model.encode(
                    text_list[start:end],
                    batch_size=batch_size,
                    show_progress_bar=True,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                ).astype(np.float32, copy=False)
                np.save(chunk_file, arr)

            chunk_arrays.append(arr)

        embeddings = np.vstack(chunk_arrays).astype(np.float32, copy=False)
        shutil.rmtree(chunk_dir, ignore_errors=True)
    else:
        embeddings = st_model.encode(
            text_list,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32, copy=False)

    # Guarantee float32 + unit L2 norm even if an upstream model skips normalization
    embeddings = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = np.divide(embeddings, np.where(norms > 0, norms, 1.0)).astype(np.float32, copy=False)

    elapsed = time.perf_counter() - t0
    np.save(npy_path, embeddings)
    print(f"[features] Saved embeddings {embeddings.shape} ({embeddings.dtype}) -> {npy_path} ({elapsed:.1f}s)")

    if ids_list is not None:
        _save_ids(ids_list, ids_path)
        print(f"[features] Saved aligned IDs ({len(ids_list):,}) -> {ids_path}")

    return embeddings


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute and cache L2-normalized float32 embeddings in load_with_splits order (T7)."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PARQUET, help="Cleaned Parquet file path.")
    parser.add_argument(
        "--split-ids",
        type=Path,
        default=DEFAULT_SPLIT_CSV,
        help="Path to split_ids.csv (default: data/splits/split_ids.csv). Pass 'none' to skip split alignment.",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default=None, help="'cuda', 'mps', 'cpu', or omit for auto.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--cache-tag", type=str, default=None, help="Optional filename suffix (None -> embeddings_<model>.npy).")
    parser.add_argument("--text-col", type=str, default="clean_abstract")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=25_000)
    parser.add_argument("--force-recompute", action="store_true")
    return parser


def main() -> None:
    from src.data import load_dataset, load_with_splits

    args = _build_cli().parse_args()
    if args.split_ids is not None and str(args.split_ids).lower() != "none":
        df = load_with_splits(args.data, args.split_ids)
    else:
        df = load_dataset(args.data)

    embed_corpus(
        texts=df[args.text_col].tolist(),
        model_name=args.model,
        device=args.device,
        cache_dir=args.cache_dir,
        cache_tag=args.cache_tag,
        ids=df["id"].astype(str).tolist(),
        batch_size=args.batch_size,
        chunk_size=args.chunk_size if args.chunk_size > 0 else None,
        force_recompute=args.force_recompute,
    )


if __name__ == "__main__":
    main()
