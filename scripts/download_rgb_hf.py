"""Download How2Sign frontal RGB sentence clips from Hugging Face."""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "Dataset" / "How2sign"
TMP = OUT / "_downloads" / "hf_rgb"
HF_REPO = "aipieces/How2Sign"

# Sharded packs on HF (train ~32 x ~1GB; val already local for us)
ASSETS = {
    "train": {
        "files": [f"train_rgb_front_clips/shard_{i:03d}_032.zip" for i in range(1, 33)],
        "dest": OUT / "train_rgb_front",
        "min_bytes": 10_000_000,
    },
    "val": {
        "files": [f"val_rgb_front_clips/shard_{i:03d}_018.zip" for i in range(1, 19)],
        "dest": OUT / "val_rgb_front",
        "min_bytes": 10_000_000,
    },
}


def _download(filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    TMP.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {filename} ...", flush=True)
    path = hf_hub_download(
        repo_id=HF_REPO,
        repo_type="dataset",
        filename=filename,
        local_dir=str(TMP),
        local_dir_use_symlinks=False,
    )
    return Path(path)


def _extract_zip(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {archive.name} -> {dest}", flush=True)
    with zipfile.ZipFile(archive, "r") as zf:
        zf.extractall(dest)


def _count_mp4(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(1 for _ in folder.rglob("*.mp4"))


def _flatten_mp4(dest: Path) -> None:
    for mp4 in list(dest.rglob("*.mp4")):
        if mp4.parent != dest:
            target = dest / mp4.name
            if not target.exists():
                shutil.move(str(mp4), str(target))


def download_split(split: str, max_files: int = 0, start: int = 1) -> None:
    asset = ASSETS[split]
    dest = Path(asset["dest"])
    files = list(asset["files"])
    # Allow resume from shard index (1-based)
    if start > 1:
        files = [f for f in files if int(Path(f).stem.split("_")[1]) >= start]
    if max_files > 0:
        files = files[:max_files]

    for filename in files:
        shard_name = Path(filename).name
        done_marker = dest / f".extracted_{shard_name}"
        if done_marker.exists():
            print(f"skip extracted {shard_name}", flush=True)
            continue
        try:
            path = _download(filename)
        except Exception as exc:  # noqa: BLE001
            print(f"skip {filename}: {exc}", flush=True)
            continue
        if path.stat().st_size < asset["min_bytes"]:
            print(f"too small {path} ({path.stat().st_size})", flush=True)
            continue
        if path.suffix == ".zip":
            _extract_zip(path, dest)
            _flatten_mp4(dest)
            done_marker.write_text("ok\n", encoding="utf-8")
        else:
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest / path.name)

    n = _count_mp4(dest)
    print(f"{split}: {n} mp4 files in {dest}", flush=True)
    if n > 0:
        (dest / ".download_partial").write_text(f"mp4={n}\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val", "both"], default="train")
    parser.add_argument("--max-files", type=int, default=2, help="How many shards this run")
    parser.add_argument("--start", type=int, default=1, help="Start shard number (1-based)")
    args = parser.parse_args()
    if args.split in ("val", "both"):
        dest = OUT / "val_rgb_front"
        if _count_mp4(dest) > 100:
            print(f"Val RGB already present: {_count_mp4(dest)} clips", flush=True)
        else:
            download_split("val", max_files=args.max_files or 18, start=args.start)
    if args.split in ("train", "both"):
        download_split("train", max_files=args.max_files, start=args.start)


if __name__ == "__main__":
    main()
