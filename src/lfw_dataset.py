"""Đọc các cặp LFW Kaggle; không tải dữ liệu và không suy diễn nhãn."""
from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class LFWPair:
    index: int
    image_a: Path
    image_b: Path
    label: int  # 1 same, 0 different


def resolve_lfw_images(dataset_dir: Path) -> Path:
    base = Path(dataset_dir)
    for name in ("lfw-deepfunneled", "lfw_funneled", "lfw", "lfw-original"):
        candidate = base / name
        if candidate.is_dir():
            # Common Kaggle package may have one more nested folder.
            nested = candidate / name
            return nested if nested.is_dir() else candidate
    raise FileNotFoundError(f"No LFW image folder found under {base}")


def _image(base: Path, name: str, index: str) -> Path:
    name = name.strip().replace(" ", "_")
    try:
        number = int(float(index))
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid LFW image index {index!r}") from e
    return base / name / f"{name}_{number:04d}.jpg"


def _from_row(row: list[str]) -> tuple[str, str, str, str, int] | None:
    # The Kaggle CSV mirrors official pairs.txt: positive has name,i,j;
    # negative has nameA,i,nameB,j. Some CSV exports pad with blank cells.
    clean = [str(v).strip() for v in row if str(v).strip() and str(v).strip().lower() != "nan"]
    if len(clean) == 3:
        name, i, j = clean
        if i.isdigit() and j.isdigit():
            return name, i, name, j, 1
    if len(clean) == 4:
        name_a, i, name_b, j = clean
        if i.isdigit() and j.isdigit():
            return name_a, i, name_b, j, 0
    return None


def load_lfw_pairs(dataset_dir: Path, *, require_images: bool = True) -> list[LFWPair]:
    base = Path(dataset_dir)
    file = base / "pairs.csv"
    if not file.exists():
        raise FileNotFoundError(f"Missing LFW pairs CSV: {file}")
    images = resolve_lfw_images(base)
    pairs: list[LFWPair] = []
    with file.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    for row_no, row in enumerate(rows, start=1):
        if not any(x.strip() for x in row):
            continue
        parsed = _from_row(row)
        if parsed is None:
            # Skip only first row if header, or official LFW fold header (e.g. 10,300).
            if row_no == 1 or (len([x for x in row if x.strip()]) in (1, 2) and all(x.strip().isdigit() for x in row if x.strip())):
                continue
            raise ValueError(f"Unrecognized pairs.csv row {row_no}: {row!r}. Check CSV schema.")
        a, idx_a, b, idx_b, label = parsed
        path_a, path_b = _image(images, a, idx_a), _image(images, b, idx_b)
        if require_images and (not path_a.is_file() or not path_b.is_file()):
            raise FileNotFoundError(f"Row {row_no}: missing image: {path_a} / {path_b}")
        pairs.append(LFWPair(len(pairs), path_a, path_b, label))
    if not pairs:
        raise ValueError("No valid pairs in pairs.csv")
    return pairs
