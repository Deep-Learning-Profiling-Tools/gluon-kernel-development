# Gluon Kernel Development Skill

A Codex skill for writing, validating, profiling, and improving GPU kernels with Triton's experimental Gluon language.

The workflow starts from a reference PyTorch implementation, builds a Triton baseline, ports the kernel to Gluon using tutorial-derived API examples, verifies correctness, and then improves performance with a top-down measurement process. Proton establishes throughput and latency; generated GPU IR exposes obvious code-generation problems; focused NCU profiling explains remaining bottlenecks; autotuning comes last.

## Install

Ask Codex to install the skill from this repository:

```text
$skill-installer Install the skill from https://github.com/Deep-Learning-Profiling-Tools/gluon-kernel-development/tree/main/skills/gluon-kernel-development
```

Restart Codex after installation so the new skill is discovered.

## Contents

- `SKILL.md`: the kernel-development workflow.
- `references/api-usage-reference.md`: concise Gluon API and layout examples distilled from the tutorials.
- `references/performance-reference.md`: optimization patterns distilled from Gluon tutorials and examples.
- `references/profiling-benchmarking-autotuning.md`: Proton-first benchmarking, selective NCU analysis, and autotuning guidance.
- `references/correctness-checks.md`: representative-input, tolerance, and sanitizer checks.
- `MEMORY.md`: an intentionally empty task-memory template for recording hypotheses, code changes, measured ground truth, and successful or failed optimizations in an installed copy.

The skill is self-contained and does not assume that a Triton checkout is present in the workspace.

## Contributing

Keep `MEMORY.md` as a template. Do not publish task-specific measurements, machine details, or user code recorded by an installed copy of the skill.
