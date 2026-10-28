"""Concatenate one reviewed MP4 per gloss token into a single video."""

from pathlib import Path


def compose_clips(gloss, clips_directory, output_path):
    """Write a joined video. Returns the gloss tokens that have no clip."""
    clips_directory = Path(clips_directory)
    output_path = Path(output_path)
    missing = []
    paths = []
    for token in gloss or []:
        clip_path = clips_directory / f"{token}.mp4"
        if clip_path.exists():
            paths.append(clip_path)
        else:
            missing.append(token)
    if missing or not paths:
        return missing

    import imageio.v2 as imageio

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for clip_path in paths:
            reader = imageio.get_reader(clip_path)
            metadata = reader.get_meta_data()
            if writer is None:
                writer = imageio.get_writer(output_path, fps=metadata.get("fps", 8))
            for frame in reader:
                writer.append_data(frame)
            reader.close()
    finally:
        if writer is not None:
            writer.close()
    return []


def write_missing_report(gloss, missing, report_path):
    """Save a short text report next to the composed video."""
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    requested = " ".join(gloss or [])
    absent = ", ".join(missing) if missing else "none"
    path.write_text(
        f"Requested gloss: {requested}\nMissing clips: {absent}\n",
        encoding="utf-8",
    )
