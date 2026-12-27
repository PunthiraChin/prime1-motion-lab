"""Fetch and verify the pinned Prime 1 (QYRO Q1) robot and pose-estimator assets."""

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
MANIFEST = ASSETS / "q1-asset-manifest.json"
COMMIT = "88853553312577e071c3905a8a65ae22b2c3e8ee"
ARCHIVE = f"https://codeload.github.com/QyroTech/qyro-q1-urdf/zip/{COMMIT}"
POSE_MODEL = ASSETS / "models/pose_landmarker_full.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
POSE_MODEL_SHA256 = "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def install_assets() -> None:
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))
    missing = {
        relative_path: digest
        for relative_path, digest in expected.items()
        if not (ASSETS / relative_path).is_file()
        or sha256((ASSETS / relative_path).read_bytes()) != digest
    }
    if not missing:
        print(f"Prime 1 (Q1) assets ready ({len(expected)} verified files).")
        return

    print(f"Downloading pinned Prime 1 (QYRO Q1) model files from QyroTech ({COMMIT[:7]})…", flush=True)
    with tempfile.TemporaryDirectory(prefix="q1-lab-assets-") as tmp:
        archive_path = Path(tmp) / "q1.zip"
        with urllib.request.urlopen(ARCHIVE, timeout=60) as response, archive_path.open("wb") as file:
            shutil.copyfileobj(response, file)
        with zipfile.ZipFile(archive_path) as archive:
            files = {}
            for relative_path, digest in missing.items():
                data = archive.read(f"qyro-q1-urdf-{COMMIT}/{relative_path}")
                if sha256(data) != digest:
                    raise ValueError(f"Checksum mismatch for {relative_path}")
                files[relative_path] = data
        for relative_path, data in files.items():
            target = ASSETS / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    print(f"Prime 1 (Q1) assets ready ({len(expected)} verified files).")


def install_pose_model() -> None:
    if POSE_MODEL.is_file() and sha256(POSE_MODEL.read_bytes()) == POSE_MODEL_SHA256:
        print("MediaPipe pose model ready.")
        return
    print("Downloading Google MediaPipe pose model…", flush=True)
    with urllib.request.urlopen(POSE_MODEL_URL, timeout=60) as response:
        data = response.read()
    if sha256(data) != POSE_MODEL_SHA256:
        raise ValueError("MediaPipe pose model checksum mismatch.")
    POSE_MODEL.parent.mkdir(parents=True, exist_ok=True)
    POSE_MODEL.write_bytes(data)
    print("MediaPipe pose model ready.")


if __name__ == "__main__":
    try:
        install_assets()
        install_pose_model()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise SystemExit(
            f"Could not set up the lab assets. Check your internet connection and retry. Details: {exc}"
        )
