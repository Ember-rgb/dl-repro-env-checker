# dl-repro-env-checker

`dl-repro-env-checker` is a Claude skill for deep learning environment deployment work. It guides environment setup, dependency installation, compatibility checking, high-risk package pre-checks, error diagnosis, and minimal run verification so a project can install cleanly and execute correctly before deeper research work begins.

## When It Triggers

Use for deep learning project environment setup, dependency installation, requirements conflict resolution, CUDA/MPS compatibility checks, and high-risk dependency pre-checks (mmcv, flash-attn, deepspeed, apex, xformers) and error diagnosis. Must trigger when the user mentions reproducing a paper, setting up an environment, requirements.txt, environment.yml, Dockerfile, CUDA version, Apple Silicon, conda environment crash, pip install failure, source build error, train.py error, model weight loading failure, import error, or pastes any installation/runtime error log. Also trigger when the user says things like "how do I install this project", "it won't run", or "my environment is broken". Default scope: environment deployment, dependency installation, runtime prerequisites, and minimal run verification. Does NOT cover training strategy, model tuning, or paper method analysis.

## What It Does Not Do

This skill is limited to deployment, execution, and runability verification. It does not analyze paper methods, optimize training strategy, tune models, or guarantee that published research metrics will match after installation.

## Verification Model

The skill uses a two-level verification model.

- L1 means deployment verification. The environment must be clean, dependencies must install, the framework must import, required assets must load, and the project must complete a minimal real run such as the official demo, sample inference, or a single forward pass.
- L2 means research reproduction verification. This is optional and only applies when the user explicitly wants to chase paper-aligned numbers. It covers things like seeds, evaluation configuration, dataset splits, checkpoint exactness, and numerical precision differences.

L1 passing means the deployment goal is met. L2 is a separate research task.

## Quick Start

Example input:

```text
Please help me install this project: https://github.com/example/research-repo
```

Typical output from the skill:

- Recommended commit or release anchor
- Compatibility matrix for Python, PyTorch, CUDA/MPS/CPU, and key dependencies
- Recommended deployment path, with Docker preferred when viable
- Exact install commands with notes
- Asset checklist for weights, datasets, or gated resources
- High-risk warnings and fallback path
- L1 verification plan and failure rollback guidance

## Requirements

- Claude with web search access enabled

## Version

v5.2
