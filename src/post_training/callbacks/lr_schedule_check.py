"""Check in the job that a warmup-stable-decay (WSD) schedule fits in the training run.

The submission phase does this check when it knows the step count. With
``training.num_train_epochs``, only the Trainer knows it, from the length of the
dataset. This callback repeats the check at the start of training, before the
first step.
"""

from __future__ import annotations

from transformers import TrainerCallback

from post_training.utils.lr_scheduler import check_wsd_budget


class WSDBudgetCheckCallback(TrainerCallback):
    """Stop the run if the WSD warmup and decay are longer than the training run."""

    def on_train_begin(self, args, state, control, **kwargs):
        decay_steps = (args.lr_scheduler_kwargs or {}).get("num_decay_steps")
        if decay_steps is None:
            return
        # The same warmup value that the Trainer gives to the scheduler.
        check_wsd_budget(args.get_warmup_steps(state.max_steps), decay_steps, state.max_steps)
