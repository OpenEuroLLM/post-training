"""Give checkpoint files the read access that the umask permits.

``safetensors`` writes a file through a temporary file and renames it. A temporary
file has mode ``600``, whatever the umask is, so ``model.safetensors`` is readable
only for the Unix user that ran the job. In an allocation that a different user
owns (an external orchestrator), the owner of the run directory cannot read the
weights of their own run.

The job sets ``umask 002`` to share its files with the group. This module gives
the read access of that rule to the files that ignored it (mode ``644``).
"""

from __future__ import annotations

import logging
import os
import stat
from pathlib import Path

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

logger = logging.getLogger(__name__)


def _read_umask() -> int:
    """Return the umask of the process.

    ``os.umask`` can only read the mask by setting a new one, for the whole
    process. The new mask is the most private one, so a file that a different
    thread makes between the two calls is more private, not more open.
    """
    umask = os.umask(0o077)
    os.umask(umask)
    return umask


# Read once, at import: scripts/train.py imports this module before the trainer
# exists, so no thread of this process writes files yet. apply_umask must not
# change the umask in training, when background threads can make files.
_UMASK = _read_umask()


def apply_umask(directory: str | Path) -> None:
    """Add to each file below *directory* the read bits that the umask permits.

    The umask is the one of the process at import. Bits are only added. With a
    private umask (``077``) nothing changes.
    """
    permitted = 0o444 & ~_UMASK

    for path in Path(directory).rglob("*"):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            mode = stat.S_IMODE(path.stat().st_mode)
            if mode | permitted != mode:
                path.chmod(mode | permitted)
        except OSError as error:
            # Not the owner of the file, or a different rank removed it.
            logger.warning("Cannot set the access rights of %s: %s", path, error)


class CheckpointPermissionsCallback(TrainerCallback):
    """Make the files of each training checkpoint readable, as the umask permits."""

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> None:
        # Rank 0 writes the weights. The files of the other ranks obey the umask.
        if not state.is_world_process_zero:
            return
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if checkpoint.is_dir():
            apply_umask(checkpoint)
