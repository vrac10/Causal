"""Modal dataset downloader — pulls FF++, Celeb-DF, DFDC directly into the Modal Volume.

All downloads happen inside Modal containers (data center speeds, no local disk needed).
Run once before any experiments:

  modal run modal_jobs/modal_dataset_downloader.py::download_all
  modal run modal_jobs/modal_dataset_downloader.py::inspect

Secrets required in 'circuit-pruning-secrets':
  KAGGLE_USERNAME  — covers all three datasets
  KAGGLE_KEY       — same

BEFORE RUNNING — accept competition/dataset rules on Kaggle:
  FF++     : https://www.kaggle.com/datasets/xdxd003/ff-c23         (click Download)
  Celeb-DF : https://www.kaggle.com/datasets/reubensuju/celeb-df-v2 (click Download)
  DFDC     : https://www.kaggle.com/c/deepfake-detection-challenge   (click "Late Submission" / Join)
"""
import modal

# ------------------------------------------------------------------
# Image — includes download tools on top of the base image
# ------------------------------------------------------------------
downloader_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("wget", "curl", "unzip", "p7zip-full", "git", "ffmpeg")
    .pip_install(
        "kaggle==1.6.6",       # all three datasets via Kaggle API
        "tqdm==4.66.1",
        "requests==2.31.0",
        "rich==13.7.0",
    )
    .add_local_python_source("circuit_pruning")
)

# Persistent dataset volume — same one all training/eval jobs mount
data_vol = modal.Volume.from_name("deepfake-datasets", create_if_missing=True)

app = modal.App("circuit-pruning-dataset-downloader")

_secrets = [modal.Secret.from_name("circuit-pruning-secrets")]

# ------------------------------------------------------------------
# Shared helpers
# ------------------------------------------------------------------

FFPP_KAGGLE_DATASET = "xdxd003/ff-c23"  # https://www.kaggle.com/datasets/xdxd003/ff-c23


def _setup_kaggle_credentials() -> None:
    """Write kaggle.json from Modal Secrets and set env vars for the subprocess.

    Both the JSON file AND env vars are set so the kaggle CLI works regardless
    of how it discovers credentials in this container.
    """
    import json
    import os
    from pathlib import Path

    username = os.environ.get("KAGGLE_USERNAME", "")
    key = os.environ.get("KAGGLE_KEY", "")

    if not username or not key:
        raise RuntimeError(
            "\n"
            "  KAGGLE_USERNAME and KAGGLE_KEY are missing from 'circuit-pruning-secrets'.\n"
            "  1. Go to https://www.kaggle.com/settings → API → Create New Token\n"
            "  2. Add KAGGLE_USERNAME and KAGGLE_KEY to your Modal secret group.\n"
        )

    # Write JSON credential file (kaggle CLI primary lookup path)
    kaggle_dir = Path("/root/.kaggle")
    kaggle_dir.mkdir(exist_ok=True)
    cred_path = kaggle_dir / "kaggle.json"
    with open(cred_path, "w") as f:
        json.dump({"username": username, "key": key}, f)
    os.chmod(cred_path, 0o600)

    # Also export as env vars so subprocess inherits them via os.environ
    os.environ["KAGGLE_USERNAME"] = username
    os.environ["KAGGLE_KEY"] = key


def _run_kaggle(args: list, check: bool = True) -> "subprocess.CompletedProcess":
    """Run a kaggle CLI command with inherited environment (includes credentials)."""
    import os
    import subprocess
    return subprocess.run(["kaggle"] + args, env=os.environ, check=check)


def _extract_frames_from_videos(video_dir: str, out_dir: str, fps: int = 1) -> int:
    """Extract frames from all .mp4 files in video_dir using ffmpeg."""
    import subprocess
    import os
    from pathlib import Path

    video_dir_p = Path(video_dir)
    out_dir_p = Path(out_dir)
    total = 0

    for video_path in sorted(video_dir_p.rglob("*.mp4")):
        video_id = video_path.stem
        frame_dir = out_dir_p / video_id
        frame_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg", "-i", str(video_path),
            "-vf", f"fps={fps}",
            "-q:v", "2",
            str(frame_dir / "%04d.png"),
            "-loglevel", "error",
        ]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode == 0:
            n_frames = len(list(frame_dir.glob("*.png")))
            total += n_frames

    return total


# ------------------------------------------------------------------
# FF++ Downloader — via Kaggle (no FF++ password needed)
# ------------------------------------------------------------------

@app.function(
    image=downloader_image,
    volumes={"/data": data_vol},
    secrets=_secrets,
    timeout=21600,  # 6 hours — FF++ is large
    memory=8192,
)
def download_ffpp(extract_fps: int = 1):
    """Download FaceForensics++ (c23) from Kaggle into /data/ffpp/.

    Source: https://www.kaggle.com/datasets/xdxd003/ff-c23
    Requires KAGGLE_USERNAME + KAGGLE_KEY in 'circuit-pruning-secrets'.

    The Kaggle dataset contains pre-extracted frames organised as:
      original/   — real videos
      manipulated/<method>/  — Deepfakes, Face2Face, FaceSwap, NeuralTextures

    Args:
        extract_fps: if the dataset contains raw videos (not frames), extract
                     at this fps. If it already contains frames, this is ignored.
    """
    import shutil
    import subprocess
    from pathlib import Path
    from rich.console import Console

    console = Console()
    out_root = Path("/data/ffpp")
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/ffpp_kaggle")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    _setup_kaggle_credentials()
    console.print(f"[bold cyan]Downloading FF++ c23 from Kaggle ({FFPP_KAGGLE_DATASET})...[/]")

    result = _run_kaggle(
        ["datasets", "download", "-d", FFPP_KAGGLE_DATASET, "-p", str(tmp_dir), "--unzip"],
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Kaggle download failed (exit {result.returncode}).\n"
            "  → Visit https://www.kaggle.com/datasets/xdxd003/ff-c23 and click Download to accept terms."
        )

    console.print("Download complete. Organising into expected directory layout...")

    # The Kaggle dataset (xdxd003/ff-c23) contains frames already.
    # Layout varies by uploader; we normalise to our expected structure:
    #   /data/ffpp/original_sequences/actors/c23/frames/<video_id>/<frame>.png
    #   /data/ffpp/manipulated_sequences/<method>/c23/frames/<video_id>/<frame>.png
    #
    # Walk the downloaded tree and remap to our layout.
    _remap_ffpp_layout(tmp_dir, out_root, extract_fps=extract_fps, console=console)

    data_vol.commit()
    console.print("[bold green]FF++ download complete. Committed to volume.[/]")
    return {"status": "complete", "root": str(out_root)}


def _remap_ffpp_layout(src: "Path", dst: "Path", extract_fps: int, console) -> None:
    """Normalise the Kaggle FF++ download into our expected directory layout."""
    import shutil
    from pathlib import Path

    src = Path(src)
    dst = Path(dst)

    METHOD_MAP = {
        "original": ("original_sequences/actors", True),
        "real": ("original_sequences/actors", True),
        "Deepfakes": ("manipulated_sequences/Deepfakes", False),
        "Face2Face": ("manipulated_sequences/Face2Face", False),
        "FaceSwap": ("manipulated_sequences/FaceSwap", False),
        "NeuralTextures": ("manipulated_sequences/NeuralTextures", False),
        "deepfakes": ("manipulated_sequences/Deepfakes", False),
        "face2face": ("manipulated_sequences/Face2Face", False),
        "faceswap": ("manipulated_sequences/FaceSwap", False),
        "neuraltextures": ("manipulated_sequences/NeuralTextures", False),
    }

    for item in sorted(src.rglob("*")):
        if not item.is_dir():
            continue
        folder_name = item.name
        if folder_name.lower() in {k.lower() for k in METHOD_MAP}:
            # Find the matching key (case-insensitive)
            key = next(k for k in METHOD_MAP if k.lower() == folder_name.lower())
            rel_path, is_real = METHOD_MAP[key]
            target = dst / rel_path / "c23" / "frames"
            target.mkdir(parents=True, exist_ok=True)

            # Copy or move contents
            for sub in item.iterdir():
                dest_sub = target / sub.name
                if not dest_sub.exists():
                    shutil.copytree(str(sub), str(dest_sub)) if sub.is_dir() else shutil.copy2(str(sub), str(dest_sub))

            console.print(f"  Mapped {folder_name} → {target.relative_to(dst)}")


# ------------------------------------------------------------------
# Celeb-DF Downloader — via Kaggle (Google Drive is rate-throttled)
# ------------------------------------------------------------------

CELEBDF_KAGGLE_DATASET = "reubensuju/celeb-df-v2"  # https://www.kaggle.com/datasets/reubensuju/celeb-df-v2

@app.function(
    image=downloader_image,
    volumes={"/data": data_vol},
    secrets=_secrets,
    timeout=7200,
)
def download_celebdf(extract_fps: int = 1):
    """Download Celeb-DF v2 from Kaggle into /data/celebdf/.

    Source: https://www.kaggle.com/datasets/reubensuju/celeb-df-v2
    Requires KAGGLE_USERNAME + KAGGLE_KEY in 'circuit-pruning-secrets'.

    BEFORE RUNNING: visit the dataset page and click Download to accept terms.
    """
    import subprocess
    from pathlib import Path
    from rich.console import Console

    console = Console()
    out_root = Path("/data/celebdf")
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/celebdf")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    _setup_kaggle_credentials()
    console.print(f"[bold cyan]Downloading Celeb-DF v2 from Kaggle ({CELEBDF_KAGGLE_DATASET})...[/]")

    result = _run_kaggle(
        ["datasets", "download", "-d", CELEBDF_KAGGLE_DATASET, "-p", str(tmp_dir), "--unzip"],
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Kaggle download failed (exit {result.returncode}).\n"
            "  → Make sure you've accepted the dataset terms at:\n"
            f"    https://www.kaggle.com/datasets/{CELEBDF_KAGGLE_DATASET}\n"
            "  → Click the Download button on that page before running this script."
        )

    console.print("Download complete. Organising layout...")

    # Kaggle dataset layout varies — walk and map to our expected structure:
    #   /data/celebdf/Celeb-real/<video_id>/<frame>.png
    #   /data/celebdf/Celeb-synthesis/<video_id>/<frame>.png
    #   /data/celebdf/YouTube-real/<video_id>/<frame>.png
    FOLDER_MAP = {
        "Celeb-real": "Celeb-real",
        "celeb_real": "Celeb-real",
        "Celeb-synthesis": "Celeb-synthesis",
        "celeb_synthesis": "Celeb-synthesis",
        "YouTube-real": "YouTube-real",
        "youtube_real": "YouTube-real",
    }

    for item in sorted(tmp_dir.rglob("*")):
        if not item.is_dir():
            continue
        mapped = FOLDER_MAP.get(item.name)
        if mapped:
            target = out_root / mapped
            target.mkdir(parents=True, exist_ok=True)
            # Check if contents are frames (png/jpg) or videos (mp4)
            has_videos = any(item.rglob("*.mp4"))
            if has_videos:
                console.print(f"  Extracting frames: {item.name}...")
                n = _extract_frames_from_videos(str(item), str(target), fps=extract_fps)
                console.print(f"    {n} frames extracted")
            else:
                import shutil
                shutil.copytree(str(item), str(target), dirs_exist_ok=True)
                n = sum(1 for _ in target.rglob("*.png")) + sum(1 for _ in target.rglob("*.jpg"))
                console.print(f"  Copied {n} frames for {item.name}")

    # Copy test list if present
    for test_list in tmp_dir.rglob("List_of_testing_videos.txt"):
        import shutil
        shutil.copy(test_list, out_root / "List_of_testing_videos.txt")
        break

    data_vol.commit()
    console.print("[bold green]Celeb-DF download complete. Committed to volume.[/]")
    return {"status": "complete", "root": str(out_root)}


# ------------------------------------------------------------------
# DFDC Downloader
# ------------------------------------------------------------------

@app.function(
    image=downloader_image,
    volumes={"/data": data_vol},
    secrets=_secrets,
    timeout=21600,
    memory=8192,
)
def download_dfdc(
    parts: str = "0",
    extract_fps: int = 1,
):
    """Download DFDC (subset) from Kaggle into /data/dfdc/.

    Requires KAGGLE_USERNAME + KAGGLE_KEY in 'circuit-pruning-secrets'.

    DFDC is used ONLY for OOD evaluation — we need ~1,000 frames total.
    One part (~10 GB, ~400 videos) gives thousands of frames at 1 fps,
    far more than needed. The full dataset is 470 GB across 50 parts —
    do NOT download all of it.

    Parts available: 0–49. Default: part 0 only (~10 GB).
    To add more OOD diversity: --parts 0,1  (~20 GB, still fine).

    Args:
        parts: comma-separated part indices to download. Default '0' is sufficient.
        extract_fps: frames per second to extract (1 = ~10 frames per 10s video).
    """
    import os
    import json
    import subprocess
    from pathlib import Path
    from rich.console import Console

    console = Console()
    out_root = Path("/data/dfdc")
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/dfdc")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    _setup_kaggle_credentials()

    part_list = [int(p.strip()) for p in parts.split(",")]
    console.print(f"[bold cyan]Downloading DFDC part(s): {part_list} (~{len(part_list)*10} GB)[/]")
    console.print(
        "[yellow]NOTE: You must have accepted the DFDC competition rules at[/]\n"
        "  https://www.kaggle.com/c/deepfake-detection-challenge\n"
        "  (click 'Late Submission' → agree to rules). 401 errors = rules not yet accepted.\n\n"
        "[dim]Reminder: 1 part is enough for evaluation — don't download all 50.[/]"
    )

    failed_parts = []
    for part_num in part_list:
        part_str = f"dfdc_train_part_{part_num}"
        console.print(f"\n  Downloading {part_str}...")
        result = _run_kaggle(
            [
                "competitions", "download",
                "-c", "deepfake-detection-challenge",
                "-f", f"{part_str}.zip",
                "-p", str(tmp_dir),
            ],
            check=False,
        )
        if result.returncode != 0:
            console.print(f"  [red]Failed part {part_num} (exit {result.returncode})[/]")
            failed_parts.append(part_num)
            continue

        zip_path = tmp_dir / f"{part_str}.zip"
        if zip_path.exists():
            console.print(f"  Extracting {part_str}...")
            subprocess.run(["unzip", "-q", str(zip_path), "-d", str(tmp_dir / part_str)], check=True)
            zip_path.unlink()

    if failed_parts:
        console.print(
            f"\n[red]Failed parts: {failed_parts}[/]\n"
            "If you see 401 errors:\n"
            "  1. Go to https://www.kaggle.com/c/deepfake-detection-challenge\n"
            "  2. Click 'Late Submission' and accept the competition rules\n"
            "  3. Re-run this function\n"
        )

    # Download per-part metadata JSON
    console.print("\nDownloading metadata...")
    _run_kaggle(
        [
            "competitions", "download",
            "-c", "deepfake-detection-challenge",
            "-f", "train_sample_metadata.json",
            "-p", str(tmp_dir),
        ],
        check=False,
    )

    # Extract frames and build unified metadata
    all_metadata = {}
    frames_dir = out_root / "frames"
    frames_dir.mkdir(exist_ok=True)

    for part_num in part_list:
        part_dir = tmp_dir / f"dfdc_train_part_{part_num}"
        if not part_dir.exists():
            continue

        meta_file = part_dir / "metadata.json"
        if meta_file.exists():
            with open(meta_file) as f:
                part_meta = json.load(f)
            all_metadata.update(part_meta)

        # Extract frames from videos in this part
        console.print(f"  Extracting frames from part {part_num}...")
        n = _extract_frames_from_videos(str(part_dir), str(frames_dir), fps=extract_fps)
        console.print(f"    {n} frames extracted")

    # Save merged metadata
    with open(out_root / "metadata.json", "w") as f:
        json.dump(all_metadata, f, indent=2)
    console.print(f"Metadata saved: {len(all_metadata)} videos indexed.")

    data_vol.commit()
    console.print("[bold green]DFDC download complete.[/]")
    return {"status": "complete", "root": str(out_root), "videos_indexed": len(all_metadata)}


# ------------------------------------------------------------------
# Download all datasets sequentially — single entrypoint
# ------------------------------------------------------------------

@app.local_entrypoint()
def download_all(
    dfdc_parts: str = "0",
    extract_fps: int = 1,
    skip_ffpp: bool = True,
    skip_celebdf: bool = False,
    skip_dfdc: bool = False,
):
    """Download all three datasets sequentially into the Modal Volume.

    All datasets sourced from Kaggle — only KAGGLE_USERNAME + KAGGLE_KEY needed.

    Approximate download sizes:
      FF++     ~20 GB  (pre-extracted frames on Kaggle)
      Celeb-DF ~5 GB
      DFDC     ~10 GB  (1 part — sufficient for OOD evaluation)
      ─────────────────
      Total    ~35 GB

    Usage:
      modal run modal_jobs/modal_dataset_downloader.py::download_all

    Options:
      --dfdc-parts      DFDC part indices (default: '0' = ~10 GB, enough for eval)
      --extract-fps     Frames per second to extract from videos (default: 1)
      --skip-ffpp       Skip FF++ download
      --skip-celebdf    Skip Celeb-DF download
      --skip-dfdc       Skip DFDC download

    Secrets required: KAGGLE_USERNAME, KAGGLE_KEY (in 'circuit-pruning-secrets')
    Get your key at: https://www.kaggle.com/settings → API → Create New Token
    """
    print("\n" + "="*60)
    print("Dataset Downloader — all data goes directly to Modal Volume")
    print("="*60 + "\n")

    if not skip_ffpp:
        print("[1/3] Downloading FF++ c23 from Kaggle (xdxd003/ff-c23)...")
        result = download_ffpp.remote(extract_fps=extract_fps)
        print(f"  FF++ done: {result}")
    else:
        print("[1/3] Skipping FF++")

    if not skip_celebdf:
        print("\n[2/3] Downloading Celeb-DF v2 (~5 GB)...")
        result = download_celebdf.remote(extract_fps=extract_fps)
        print(f"  Celeb-DF done: {result}")
    else:
        print("[2/3] Skipping Celeb-DF")

    if not skip_dfdc:
        n_parts = len(dfdc_parts.split(","))
        print(f"\n[3/3] Downloading DFDC part(s) {dfdc_parts} (~{n_parts * 10} GB)...")
        print("      (1 part is enough for OOD evaluation — no need for all 200 GB)")
        result = download_dfdc.remote(parts=dfdc_parts, extract_fps=extract_fps)
        print(f"  DFDC done: {result}")
    else:
        print("[3/3] Skipping DFDC")

    print("\n" + "="*60)
    print("All downloads complete. Inspect with:")
    print("  modal volume ls deepfake-datasets")
    print("="*60 + "\n")


# ------------------------------------------------------------------
# Utility: inspect what's already in the volume
# ------------------------------------------------------------------

@app.function(
    image=downloader_image,
    volumes={"/data": data_vol},
    timeout=120,
)
def inspect_volume():
    """Print a summary of what datasets are already in the volume."""
    import os
    from pathlib import Path
    from rich.console import Console
    from rich.tree import Tree

    console = Console()
    root = Path("/data")

    def count_files(p: Path):
        return sum(1 for _ in p.rglob("*") if _.is_file())

    tree = Tree("[bold]/data[/] (deepfake-datasets volume)")
    for dataset_dir in sorted(root.iterdir()):
        if not dataset_dir.is_dir():
            continue
        n = count_files(dataset_dir)
        size_mb = sum(f.stat().st_size for f in dataset_dir.rglob("*") if f.is_file()) / 1e6
        branch = tree.add(f"[cyan]{dataset_dir.name}[/] — {n} files, {size_mb:.0f} MB")
        for sub in sorted(dataset_dir.iterdir()):
            if sub.is_dir():
                n_sub = count_files(sub)
                branch.add(f"{sub.name}/ ({n_sub} files)")

    console.print(tree)
    return {"datasets": [d.name for d in root.iterdir() if d.is_dir()]}


@app.local_entrypoint()
def inspect():
    """Print volume contents. Usage: modal run modal_jobs/modal_dataset_downloader.py::inspect"""
    result = inspect_volume.remote()
    print(f"\nDatasets in volume: {result['datasets']}")
