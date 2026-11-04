"""Download How2Sign realigned CSVs and frontal 2D keypoints.

Uses the official Google Drive file IDs from how2sign.github.io.
Install helper: pip install gdown
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "Dataset" / "How2sign"
TMP = OUT / "_downloads"

# Official Drive IDs from download_how2sign.sh
ASSETS = {
    "csv_train": {
        "id": "1dUHSoefk9OxKJnHrHPX--I4tpm9QD0ok",
        "name": "how2sign_realigned_train.csv",
        "dest": OUT / "how2sign_realigned_train.csv",
        "min_bytes": 100_000,
    },
    "csv_val": {
        "id": "1Vpag7VPfdTCCJSao8Pz14rlPfekRMggI",
        "name": "how2sign_realigned_val.csv",
        "dest": OUT / "how2sign_realigned_val.csv",
        "min_bytes": 50_000,
    },
    "csv_test": {
        "id": "1AgwBZW26kFHS4CWNMQTCMPGkBPkH3qCu",
        "name": "how2sign_realigned_test.csv",
        "dest": OUT / "how2sign_realigned_test.csv",
        "min_bytes": 50_000,
    },
    "kp_train": {
        "id": "1TBX7hLraMiiLucknM1mhblNVomO9-Y0r",
        "name": "train_2D_keypoints.tar.gz",
        "extract_to": OUT / "train_2D_keypoints",
        "min_bytes": 1_000_000_000,  # ~21G expected; reject HTML stubs
    },
    "kp_val": {
        "id": "1JmEsU0GYUD5iVdefMOZpeWa_iYnmK_7w",
        "name": "val_2D_keypoints.tar.gz",
        "extract_to": OUT / "val_2D_keypoints",
        "min_bytes": 100_000_000,
    },
    "kp_test": {
        "id": "1g8tzzW5BNPzHXlamuMQOvdwlHRa-29Vp",
        "name": "test_2D_keypoints.tar.gz",
        "extract_to": OUT / "test_2D_keypoints",
        "min_bytes": 100_000_000,
    },
}

CSV_KEYS = ("csv_train", "csv_val", "csv_test")
KP_KEYS = ("kp_train", "kp_val", "kp_test")


def _is_gzip(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(2) == b"\x1f\x8b"
    except OSError:
        return False


def _is_html(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            head = handle.read(200).lower()
        return b"<html" in head or b"<!doctype" in head or b"google drive" in head
    except OSError:
        return False


def _valid_download(path: Path, min_bytes: int, expect_gzip: bool) -> bool:
    if not path.exists():
        return False
    size = path.stat().st_size
    if size < min_bytes:
        print(f"Reject {path.name}: size {size} < {min_bytes}")
        return False
    if _is_html(path):
        print(f"Reject {path.name}: HTML virus-scan page, not the real file")
        return False
    if expect_gzip and not _is_gzip(path):
        print(f"Reject {path.name}: not a gzip archive")
        return False
    return True


def _gdown(file_id: str, destination: Path, min_bytes: int, expect_gzip: bool) -> None:
    import gdown

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    print(f"Downloading {destination.name} (id={file_id}) ...")
    # Prefer id= form; handles large Drive confirm pages better than uc?id= URL alone.
    out = gdown.download(id=file_id, output=str(destination), quiet=False)
    if out is None or not _valid_download(destination, min_bytes, expect_gzip):
        # Second try with explicit confirm URL helper
        url = f"https://drive.google.com/uc?id={file_id}"
        print("Retry with uc?id URL ...")
        if destination.exists():
            destination.unlink()
        gdown.download(url=url, output=str(destination), quiet=False)
    if not _valid_download(destination, min_bytes, expect_gzip):
        raise RuntimeError(
            f"Download failed for {destination.name}. "
            "Open https://how2sign.github.io/ and download the train 2D keypoints manually "
            f"into {TMP}, then re-run."
        )


def _extract_tar(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {archive.name} -> {dest}")
    with tarfile.open(archive, "r:*") as handle:
        handle.extractall(path=dest)


def download_csvs() -> None:
    for key in CSV_KEYS:
        asset = ASSETS[key]
        dest = Path(asset["dest"])
        if dest.exists() and dest.stat().st_size >= asset["min_bytes"]:
            print(f"Skip existing {dest.name}")
            continue
        tmp = TMP / asset["name"]
        _gdown(asset["id"], tmp, asset["min_bytes"], expect_gzip=False)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp), str(dest))
        print(f"Saved {dest}")


def download_keypoints(which: list[str]) -> None:
    for key in which:
        asset = ASSETS[key]
        dest = Path(asset["extract_to"])
        marker = dest / ".download_complete"
        if marker.exists():
            print(f"Skip existing keypoints {dest.name}")
            continue
        archive = TMP / asset["name"]
        if not _valid_download(archive, asset["min_bytes"], expect_gzip=True):
            if archive.exists():
                archive.unlink()
            _gdown(asset["id"], archive, asset["min_bytes"], expect_gzip=True)
        _extract_tar(archive, dest)
        marker.write_text("ok\n", encoding="utf-8")
        print(f"Ready {dest}")
        try:
            archive.unlink()
        except OSError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Download How2Sign CSVs and 2D keypoints.")
    parser.add_argument(
        "--what",
        choices=["all", "csv", "val", "train", "test", "keypoints"],
        default="all",
        help="csv=CSVs only; val/train/test=that keypoints split; keypoints=all kp; all=csv+kp",
    )
    args = parser.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)

    if args.what in ("all", "csv"):
        download_csvs()
    if args.what == "all" or args.what == "keypoints":
        download_keypoints(list(KP_KEYS))
    elif args.what == "val":
        download_csvs()
        download_keypoints(["kp_val"])
    elif args.what == "train":
        download_csvs()
        download_keypoints(["kp_train"])
    elif args.what == "test":
        download_csvs()
        download_keypoints(["kp_test"])


if __name__ == "__main__":
    main()
