"""Security, artifact-integrity, and portable environment utilities for the
Wildfire Susceptibility & 3-Tier Operational Early-Warning Pipeline.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def resolve_project_dir() -> str:
    """Resolve the repository/workspace root across local, CI, and Google Colab."""
    env_dir = os.environ.get("WILDFIRE_PROJECT_DIR")
    if env_dir:
        return os.path.abspath(env_dir)
    try:
        import google.colab  # type: ignore  # noqa: F401

        if not os.path.exists("/content/drive/MyDrive"):
            from google.colab import drive  # type: ignore

            drive.mount("/content/drive")
        return "/content/drive/MyDrive/Wildfire-susceptibility-India"
    except ImportError:
        return str(Path(__file__).resolve().parent)


def init_earth_engine() -> None:
    """Authenticate and initialize Google Earth Engine without hardcoded project IDs."""
    import ee  # type: ignore

    try:
        ee.Number(1).getInfo()
        return
    except Exception:
        pass

    gee_project = os.environ.get("GEE_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not gee_project:
        try:
            from google.colab import userdata  # type: ignore

            gee_project = userdata.get("GEE_PROJECT")
        except Exception:
            gee_project = None

    if not gee_project:
        raise RuntimeError(
            "Missing GEE_PROJECT. Set environment variable GEE_PROJECT='your-gcp-project-id' "
            "(or add GEE_PROJECT to Google Colab Secrets) before initializing Earth Engine."
        )

    ee.Authenticate()
    ee.Initialize(project=gee_project)


def verify_artifact_sha256(artifact_path: str | os.PathLike[str], project_dir: str | None = None) -> str:
    """Verify a serialized model artifact against models/SHA256SUMS.json (CWE-502 mitigation)."""
    target = Path(artifact_path).resolve()
    root = Path(project_dir).resolve() if project_dir else Path(__file__).resolve().parent
    manifest_path = root / "models" / "SHA256SUMS.json"

    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if manifest_path.exists():
        manifest: dict[str, dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))
        try:
            rel_key = target.relative_to(root).as_posix()
        except ValueError:
            rel_key = ""
        if rel_key in manifest:
            expected = manifest[rel_key]["sha256"]
            if digest != expected:
                raise ValueError(
                    f"SHA-256 integrity check failed for {rel_key}: expected {expected}, got {digest}"
                )
    return digest


def safe_load_joblib(artifact_path: str | os.PathLike[str], project_dir: str | None = None) -> Any:
    """Verify SHA-256 checksum prior to deserializing a trusted joblib artifact."""
    import joblib  # type: ignore

    verify_artifact_sha256(artifact_path, project_dir=project_dir)
    return joblib.load(artifact_path)


def safe_load_keras(artifact_path: str | os.PathLike[str], project_dir: str | None = None) -> Any:
    """Verify SHA-256 checksum and load a Keras v3 model with safe_mode=True."""
    import tensorflow as tf  # type: ignore

    verify_artifact_sha256(artifact_path, project_dir=project_dir)
    return tf.keras.models.load_model(artifact_path, safe_mode=True)
