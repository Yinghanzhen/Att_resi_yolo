"""Image I/O and batch helpers for the BAR enhancer."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageOps

from .core import BARConfig, BAREnhancer

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Load an image as an RGB uint8 array, applying EXIF orientation."""

    path = Path(path)
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        return np.asarray(image, dtype=np.uint8).copy()


def save_rgb_image(
    rgb: np.ndarray, path: str | Path, **save_kwargs
) -> Path:
    """Save an RGB uint8 image; JPEG files default to high quality."""

    path = Path(path)
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a uint8 array with shape (H, W, 3)")

    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(rgb)

    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        save_kwargs.setdefault("quality", 95)
        save_kwargs.setdefault("subsampling", 0)
    elif suffix == ".png":
        save_kwargs.setdefault("optimize", False)
    elif suffix not in IMAGE_EXTENSIONS:
        raise ValueError(
            f"unsupported output extension {path.suffix!r}; "
            f"use one of {sorted(IMAGE_EXTENSIONS)}"
        )

    image.save(path, **save_kwargs)
    return path


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _image_files(directory: Path, recursive: bool, exclude: Optional[Path] = None) -> list[Path]:
    iterator = directory.rglob("*") if recursive else directory.glob("*")
    files = sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if exclude is not None:
        exclude_resolved = exclude.resolve()
        files = [
            path
            for path in files
            if not _is_relative_to(path.resolve(), exclude_resolved)
        ]
    return files


def _default_stem_output(input_file: Path, suffix: str) -> Path:
    return input_file.with_name(f"{input_file.stem}{suffix}{input_file.suffix}")


def process_path(
    enhancer: BAREnhancer,
    input_path: str | Path,
    output_path: Optional[str | Path] = None,
    *,
    suffix: str = "_bar",
    recursive: bool = True,
    verbose: bool = True,
    **save_kwargs,
) -> list[tuple[Path, Path]]:
    """Enhance one file or a directory of files.

    Single-file behaviour
    ---------------------
    ``output_path`` omitted
        Write ``<input_stem>_bar<input_suffix>`` next to the input file.
    ``output_path`` is an existing directory, or has no suffix
        Write the default-named file inside that directory.
    Otherwise
        Treat ``output_path`` as the output image file.

    Directory behaviour
    -------------------
    All supported images are processed recursively (if ``recursive=True``) and
    the relative directory structure is preserved under ``output_path``. If
    ``output_path`` is omitted, ``<input_dir>_bar`` is created next to the input
    directory. Files that are already inside the output directory are skipped.
    """

    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"input does not exist: {input_path}")

    pairs: list[tuple[Path, Path]] = []
    save_kwargs = dict(save_kwargs)

    if input_path.is_file():
        if output_path is None:
            target = _default_stem_output(input_path, suffix)
        else:
            output = Path(output_path)
            if output.exists() and output.is_dir():
                target = output / _default_stem_output(input_path, suffix).name
            elif output.suffix == "":
                # A path without an extension is treated as an output folder.
                target = output / _default_stem_output(input_path, suffix).name
            else:
                target = output

        if input_path.resolve() == target.resolve():
            raise ValueError("output path must differ from the input path")
        pairs = [(input_path, target)]

    elif input_path.is_dir():
        input_dir = input_path
        output_dir = (
            Path(output_path)
            if output_path is not None
            else input_dir.with_name(f"{input_dir.name}{suffix}")
        )
        if output_dir.exists() and output_dir.is_file():
            raise NotADirectoryError(f"output path is a file: {output_dir}")
        if input_dir.resolve() == output_dir.resolve():
            raise ValueError("output directory must differ from the input directory")

        files = _image_files(input_dir, recursive=recursive, exclude=output_dir)
        pairs = [
            (path, output_dir / path.relative_to(input_dir)) for path in files
        ]
    else:
        raise ValueError(f"unsupported input path: {input_path}")

    if not pairs:
        raise FileNotFoundError(f"no supported images found under: {input_path}")

    started = time.perf_counter()
    total = len(pairs)
    for index, (source, target) in enumerate(pairs, start=1):
        item_started = time.perf_counter()
        enhancer.enhance_file(source, target, **save_kwargs)
        elapsed = time.perf_counter() - item_started
        if verbose:
            if total > 1:
                print(f"[{index}/{total}] {source} -> {target} ({elapsed:.2f}s)")
            else:
                print(f"{source} -> {target} ({elapsed:.2f}s)")

    if verbose and total > 1:
        print(f"done: {total} image(s) in {time.perf_counter() - started:.2f}s")

    return pairs


def enhance_image(
    input_path: str | Path,
    output_path: Optional[str | Path] = None,
    config: Optional[BARConfig] = None,
    **save_kwargs,
) -> Path:
    """Convenience wrapper: enhance a single image and return its output path."""

    enhancer = BAREnhancer(config)
    pairs = process_path(
        enhancer,
        input_path,
        output_path,
        verbose=False,
        **save_kwargs,
    )
    return pairs[0][1]


def enhance_directory(
    input_dir: str | Path,
    output_dir: Optional[str | Path] = None,
    config: Optional[BARConfig] = None,
    *,
    recursive: bool = True,
    verbose: bool = True,
    **save_kwargs,
) -> list[tuple[Path, Path]]:
    """Enhance all supported images in a directory."""

    enhancer = BAREnhancer(config)
    return process_path(
        enhancer,
        input_dir,
        output_dir,
        recursive=recursive,
        verbose=verbose,
        **save_kwargs,
    )
