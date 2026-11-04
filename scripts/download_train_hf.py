"""Download official How2Sign train 2D keypoints from Hugging Face (bypasses Drive quota)."""

from __future__ import annotations

import shutil
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "Dataset" / "How2sign"
DEST = OUT / "train_2D_keypoints"
TMP = OUT / "_downloads"
ARCHIVE = TMP / "train_2D_keypoints.tar.gz"
HF_REPO = "aipieces/How2Sign"
HF_FILE = "original/b-f-h-2d-keypoints-clips-frontal-view/train_2D_keypoints.tar.gz"
MIN_BYTES = 1_000_000_000


def main() -> None:
    marker = DEST / ".download_complete"
    if marker.exists():
        print(f"Skip: already complete at {DEST}")
        return

    TMP.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)

    if not ARCHIVE.exists() or ARCHIVE.stat().st_size < MIN_BYTES:
        print(f"Downloading {HF_FILE} from Hugging Face ...")
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=HF_REPO,
            repo_type="dataset",
            filename=HF_FILE,
            local_dir=str(TMP / "hf_cache"),
            local_dir_use_symlinks=False,
        )
        path = Path(path)
        print(f"Downloaded to {path} ({path.stat().st_size} bytes)")
        if path.resolve() != ARCHIVE.resolve():
            if ARCHIVE.exists():
                ARCHIVE.unlink()
            shutil.copy2(path, ARCHIVE)
    else:
        print(f"Using existing archive {ARCHIVE} ({ARCHIVE.stat().st_size} bytes)")

    if ARCHIVE.stat().st_size < MIN_BYTES:
        raise RuntimeError(f"Archive too small: {ARCHIVE.stat().st_size}")

    with ARCHIVE.open("rb") as handle:
        if handle.read(2) != b"\x1f\x8b":
            raise RuntimeError(f"Not gzip: {ARCHIVE}")

    print(f"Extracting {ARCHIVE.name} -> {DEST}")
    with tarfile.open(ARCHIVE, "r:*") as handle:
        handle.extractall(path=DEST)
    marker.write_text("ok\n", encoding="utf-8")
    print(f"Ready {DEST}")


if __name__ == "__main__":
    main()
