# Runtime disclosure

Context-completion generation was paused in place by the manager from 2026-11-07T17:21:22.410535+00:00 to 2026-11-07T17:28:45.742507+00:00, for **443.332 seconds**, while the required control scoring stages completed. The original process tree was resumed without restarting, changing sources, budgets, settings, CPU affinity, or checkpoints. The generation manifest records elapsed wall time including this interval; it is not overwritten or corrected. See [pause](context_completion_scheduling_pause.json) and [resume](context_completion_scheduling_resume.json).

The scheduling clarification requires sequencing full default-three worker pools within CPUs 6,7,8; remaining pools are sequential. Torch ranking retains its numerical pin of four. Prior preparation/control jobs had some overlap, so summing per-stage wall times is not a measurement of total elapsed time or CPU utilization. No GPU or external compute jobs were used.
