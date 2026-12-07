"""Download the dataset from the Hugging Face Hub."""

from __future__ import annotations

from pathlib import Path

REPO_ID = "KratosWen/LiveCPR"


def download(target: str | Path, videos: bool = True, repo_id: str = REPO_ID) -> Path:
    """Download the annotations and, optionally, the hospital videos.

    Ego-Exo4D takes and public videos are not hosted with the dataset. Their origin is listed in
    ``annotations/recordings.jsonl``; see the dataset card for how to obtain them.

    Args:
        target: Directory to download into.
        videos: Also download the hospital videos (about 4.5 GB). Annotations are always downloaded.
        repo_id: Hub repository of the dataset.

    Returns:
        The directory that holds ``annotations/`` and ``videos/``.
    """
    from huggingface_hub import snapshot_download

    patterns = ["annotations/**", "README.md"] + (["videos/**"] if videos else [])
    path = snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(target), allow_patterns=patterns)
    return Path(path)
