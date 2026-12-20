"""The folders the worker writes, checked once at startup.

A deployment that pulls new images but keeps an older compose file has no ``volume-owner`` service, so
its volumes stay owned by the user earlier workers ran as. The worker would then fail on its first model
run; checking at startup makes it fail at once, with the fix in the message.
"""

import os
from pathlib import Path

from ..database.dataset_store import datasets_dir
from ..settings import get_settings

FIX = (
    "Use the compose.yml or compose.ghcr.yml of this release: its volume-owner service gives the volumes "
    "to the user the worker runs as. If you mount these folders yourself, give them to uid {uid} and gid {gid}."
)


def worker_folders() -> list[Path]:
    """Every folder the worker writes to: runs, logs, datasets and the model caches that are set."""
    settings = get_settings()
    folders = [settings.runs_dir, settings.logs_dir, datasets_dir()]
    folders.extend(Path(os.environ[name]) for name in ("RENV_PATHS_ROOT", "UV_CACHE_DIR") if os.environ.get(name))
    for flag in os.environ.get("PYTENSOR_FLAGS", "").split(","):
        name, _, value = flag.partition("=")
        if name.strip() == "base_compiledir" and value.strip():
            folders.append(Path(value.strip()))
    return folders


def unwritable_folders(folders: list[Path]) -> list[str]:
    """The folders that exist but that this process cannot write to, each with its owner or "read-only".

    A folder that does not exist yet is not reported: whoever needs it creates it. A folder on a read-only
    file system, such as a container's read-only root with no volume mounted there, is reported as such.
    """
    found = []
    for folder in folders:
        if folder.is_dir() and not os.access(folder, os.W_OK | os.X_OK):
            if os.statvfs(folder).f_flag & os.ST_RDONLY:
                found.append(f"{folder} (read-only: no volume is mounted there)")
            else:
                owner = folder.stat()
                found.append(f"{folder} (owned by {owner.st_uid}:{owner.st_gid})")
    return found


def check_worker_folders() -> None:
    """Stop the worker if it cannot write one of its folders.

    Raises:
        SystemExit: at least one folder exists that this process cannot write to.
    """
    found = unwritable_folders(worker_folders())
    if found:
        raise SystemExit(
            f"The worker runs as {os.getuid()}:{os.getgid()} and cannot write to {', '.join(found)}. "
            + FIX.format(uid=os.getuid(), gid=os.getgid())
        )
