"""Training checkpoints, stored as git revisions on the Hugging Face Hub.

Pythia (EleutherAI):  step0, step1, ... step143000
OLMo-2 (allenai):     stage1-step<N>-tokens<T>B  (pre-training, 195 of them),
                      stage2-ingredient*-...     (final annealing), and `main` (= end of stage 2)
"""
from __future__ import annotations

import re

OLMO_REPO = "allenai/OLMo-2-0425-1B"
_OLMO_STAGE1 = re.compile(r"^stage1-step(\d+)-tokens(\d+)B$")
_ANY_STEP = re.compile(r"step(\d+)")

# Roughly log-spaced early, then even. OLMo-2 has nothing between step 300 and step 10000.
OLMO_SWEEP_TARGETS = [0, 300, 10000, 30000, 90000, 210000, 450000, 810000, 1170000, 1530000, 1907359]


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


def revision_to_step(revision: str) -> int | None:
    """Training step encoded in a revision name, or None (e.g. for `main`)."""
    m = _ANY_STEP.search(revision)
    return int(m.group(1)) if m else None


def olmo_stage1_revisions(repo_id: str = OLMO_REPO) -> list[tuple[int, str]]:
    """(step, revision) for every stage-1 checkpoint, sorted by step.  Needs the network."""
    from huggingface_hub import list_repo_refs

    out = []
    for branch in list_repo_refs(repo_id).branches:
        m = _OLMO_STAGE1.match(branch.name)
        if m:
            out.append((int(m.group(1)), branch.name))
    return sorted(out)


def nearest_revisions(available: list[tuple[int, str]], targets: list[int]) -> list[str]:
    """For each target step, the available revision with the closest step (no duplicates, order kept)."""
    picked: list[str] = []
    for t in targets:
        _, rev = min(available, key=lambda sr: abs(sr[0] - t))
        if rev not in picked:
            picked.append(rev)
    return picked


def endpoints_first(revisions: list[str]) -> list[str]:
    """Reorder so the last and first checkpoints run first: if a long sweep is cut short you
    still have both ends of the curve."""
    if len(revisions) <= 2:
        return list(revisions)
    return [revisions[-1], revisions[0]] + list(revisions[1:-1])
