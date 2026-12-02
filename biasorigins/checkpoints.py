"""Training checkpoints of Pythia (EleutherAI): git revisions named step0, step1, ... step143000."""
from __future__ import annotations


def pythia_steps() -> list[int]:
    """All 154 published steps: 0, 1, 2, 4, ... 512, then every 1000 up to 143000."""
    return [0] + [2 ** i for i in range(10)] + list(range(1000, 144000, 1000))


# ~19 checkpoints, roughly log-spaced, so early training (where things change fast) is covered.
DEFAULT_SWEEP = [0, 1, 4, 16, 64, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 96000, 143000]


def revision_name(step: int) -> str:
    if step not in set(pythia_steps()):
        raise ValueError(f"Pythia has no checkpoint at step {step}")
    return f"step{step}"


def delete_cached_revision(repo_id: str, revision: str) -> None:
    """Free disk: each checkpoint is hundreds of MB to GBs, and a sweep would fill the disk."""
    from huggingface_hub import scan_cache_dir

    info = scan_cache_dir()
    hashes = [
        rev.commit_hash
        for repo in info.repos
        if repo.repo_id == repo_id and repo.repo_type == "model"
        for rev in repo.revisions
        if revision in rev.refs
    ]
    if hashes:
        info.delete_revisions(*hashes).execute()
