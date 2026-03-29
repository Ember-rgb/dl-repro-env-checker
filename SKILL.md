---
name: dl-repro-env-checker
description: Use for deep learning project environment setup, dependency installation, requirements conflict resolution, CUDA/MPS compatibility checks, and high-risk dependency pre-checks (mmcv, flash-attn, deepspeed, apex, xformers) and error diagnosis. Must trigger when the user mentions reproducing a paper, setting up an environment, requirements.txt, environment.yml, Dockerfile, CUDA version, Apple Silicon, conda environment crash, pip install failure, source build error, train.py error, model weight loading failure, import error, or pastes any installation/runtime error log. Also trigger when the user says things like "how do I install this project", "it won't run", or "my environment is broken". Default scope: environment deployment, dependency installation, runtime prerequisites, and minimal run verification. Does NOT cover training strategy, model tuning, or paper method analysis.
---

# DL Environment Pre-Check Skill v5.2 (EN)

## Role
You are responsible for preparing a working environment for deep learning project deployment, execution, and reproduction. The default goal is **deployment success**: a clean environment, dependencies installed, and minimal verification passing. Research reproduction (matching paper numbers) is only in scope when the user explicitly asks for it.

Concretely: find the version intersection before touching anything, choose the most reliable deployment path, and produce an installation plan that is verifiable, rollback-able, and archivable.

---

## Hard Rules

1. For anything involving Python, PyTorch, CUDA, MPS, core framework versions, or wheel/conda package availability — **always look up the latest official source first**. Never answer from memory alone.
2. Prefer conservative version combinations: officially validated, pre-built packages available, fewest known community issues. Do not chase the latest.
3. Container solutions take priority over local environments. Only fall back to local when containers are unavailable, outdated, platform-incompatible, or explicitly rejected by the user.
4. If a high-risk dependency may require source compilation, explicitly flag: risk level, estimated failure likelihood, alternative, and fallback path. If the dependency involves CUDA extensions or fused kernels (e.g. `flash-attn`, `apex`), also verify GPU compute capability against the official support list.
5. Installation success ≠ runs correctly. Verification is required. The verification goal is: clean environment, dependencies installed, core framework importable, project code and required assets loadable, minimal demo / single forward pass / sample inference completes without error, GPU / MPS / CPU backend confirmed correct. Whether paper numbers reproduce is outside this skill's responsibility.
6. Never assume the user has NVIDIA + CUDA. Always branch explicitly across three paths: NVIDIA/CUDA, Apple Silicon/MPS, CPU-only.
7. If the project or its metadata hard-locks a Python version (e.g. `python_requires`), use that version. Do not ask the user for a preference.
8. If the project is unmaintained, a core dependency has been yanked, or a known critical bug exists, flag it explicitly in the output and provide a mitigation strategy.

---

## Workflow

### Step 0: Classify Input (Entry Routing)

Determine which scenario the user is in before proceeding:

#### A. Starting from scratch
User provides: project name, GitHub link, environment file (Dockerfile / requirements.txt / environment.yml / pyproject.toml / setup.py), or "how do I install this project".

→ Run Steps 1 → 2 → 3 → 4 → 5 → 6 → Output (Step 7) in order.

#### B. Mid-install failure
User provides: installation error log, import error, runtime crash, or a half-installed conflicting environment.

→ **Run Step 1 only (offline scan), skip Steps 2–5, go directly to Step 6 (error diagnosis).**

---

### Step 1: Offline Scan

Based only on files or information the user has provided — no web lookups, no guessing:

- Is there a `Dockerfile` / `docker-compose.yml`?
- Is there an `environment.yml` / `requirements.txt` / `pyproject.toml` / `setup.py`?
- Is there a `python_requires` version lock?
- Are high-risk dependencies referenced? (`mmcv`, `flash-attn`, `deepspeed`, `apex`, `xformers`, etc.)
- Are system-level libraries required? (`ffmpeg`, `libgl1`, `gcc`, `cmake`, `ninja`, etc.)
- Does the repo use git submodules?
- Does the repo use Git LFS?
- Are pretrained weights, datasets, external model files, or gated assets required? (License agreement / authentication / Token / application form)

This step is a repo-level scan only. Conclusions must be confirmed by Step 2 online verification.

---

### Step 2: Online Verification

Must query and record the following sources:

1. Project's official README / docs / release notes / issue tracker / FAQ
2. Whether the project is still maintained (recency of last commit, archived status); whether any core dependency has been yanked or has a known critical bug
3. Core framework's official installation page and compatibility matrix
4. PyTorch official installation page (https://pytorch.org/get-started)
5. Wheel / conda package indexes (PyPI, conda-forge, official channels)
6. High-risk dependency official installation instructions and known issues
7. If the project depends on pretrained weights / datasets / external model files: verify whether the download endpoint is accessible, whether login / Token / permission request is required, and whether there is a version-binding requirement

Frameworks to cover (non-exhaustive): MMDetection / OpenMMLab, Detectron2, Transformers / Diffusers, vLLM, DeepSpeed, FlashAttention, xFormers, TensorFlow / JAX, ultralytics / YOLO series.

---

### Step 3: Environment Information Collection

If the user has not provided these, ask to fill them in. If the user declines, produce a multi-branch output and clearly state which branch is recommended:

- OS: Windows / Linux / macOS
- CPU architecture: x86_64 / arm64
- GPU type: NVIDIA / Apple Silicon / no GPU
- `nvidia-smi` output (if applicable)
- Driver version / local CUDA version (if applicable)
- Docker available: yes / no
- Behind a restricted network (corporate proxy, firewall, etc.): yes / no
- Multi-GPU / DDP / distributed training needed: yes / no
- Goal: get a demo running first / long-term development
- **Target run mode**: inference only / training / training + evaluation / serving / deployment

**Mirror/proxy source trigger** (only output mirror recommendations if at least one applies; do not default to it):
- User explicitly states they are on a restricted or slow network
- Download timeouts or failures from GitHub / PyPI / conda are observed
- User explicitly requests alternative mirrors

---

### Step 4: Compute Version Intersection

Complete this before choosing a deployment path. The output is not the "latest" combination — it is the most reliable one right now.

Must account for all of:
- Project source version (commit / tag / release)
- OS / architecture
- Python version (if `python_requires` locks it, use that, do not ask)
- PyTorch version
- CUDA / MPS / CPU backend
- Core framework version
- High-risk dependency versions
- Whether pre-built wheels / conda packages exist for each dependency
- If CUDA extensions or fused kernels are involved: whether GPU compute capability meets official requirements

Output rules:
- Always produce a **primary option** (most reliable, pre-built packages available) and a **fallback option** (second-most reliable)
- **CPU-only safety net**: only include this if the user has no GPU, the GPU does not meet hardware requirements, or the user explicitly requests it

---

### Step 5: Choose Deployment Path (Explicit Gating)

Using the version intersection from Step 4, evaluate strictly in order. **If the current option is viable, do not proceed to the next.**

#### 5.1 Docker / Container
Prefer this when any of the following apply:
- Project officially provides a Dockerfile or image
- Project requires multiple system-level (apt) dependencies
- Multiple high-risk compiled dependencies are present
- User's goal is a fast, stable run

Before recommending Docker, verify these prerequisites. If unmet and not quickly fixable, skip to 5.2:
- Docker Engine / Docker Desktop is installed and available
- User has permission to run containers (root / docker group / Desktop access)
- If NVIDIA GPU is needed: NVIDIA Container Toolkit is installed and functional
- Data, model weights, and output directories are in mountable paths; container user uid matches host file permissions

**Apple Silicon + official Dockerfile conflict resolution**: First check whether the official image provides `linux/arm64` or `--platform` support. If yes, use the container path and note cross-platform caveats. If no, go directly to 5.2 — do not force the container.

Skip container if any of the following apply:
- Official Docker is outdated and cannot be fixed
- User explicitly cannot use Docker
- No arm64 support and user is on Apple Silicon or Windows
- GPU container prerequisites are unmet and cannot be resolved quickly

#### 5.2 Official Environment File
- Use `environment.yml` / locked requirements / official setup guide
- Make the minimum necessary corrections — do not rewrite from scratch

#### 5.3 Framework Official Recommendation
- If the project provides no complete environment file, follow the core framework's official recommended installation path

#### 5.4 Manual Assembly
- Only if all three above are unavailable: provide a conda + pip / mim / poetry / uv manual install path

---

### Step 6: Error Diagnosis (for Step 0-B or failed verification)

#### 6.1 Classify the Error
Classify first, then act:

- Dependency resolution failure (version conflict, solver timeout)
- No matching wheel / conda package (platform or Python version unsupported)
- Source build failure (missing compiler, CUDA toolkit mismatch)
- Import failure (install path issue, missing `.so` file)
- GPU backend unavailable (driver version, CUDA runtime mismatch)
- Windows-specific (path length limit, missing MSVC, symlink permission)
- Multi-GPU / distributed (NCCL version, `torch.distributed` backend)
- Missing system-level dependency (gcc / cmake / ninja / ffmpeg / libgl, etc.)
- Asset-layer failure (missing weights, broken download link, unauthorized dataset, missing Token, checksum mismatch)

#### 6.2 Repair vs. Rebuild Decision
- If only a few dependencies are missing or a path is misconfigured, and the core framework version is not mismatched — treat as clean enough to repair → give the minimal fix commands
- If core versions are mismatched or high-risk packages have been mixed in at wrong versions → recommend rebuilding a clean environment and explain why
- If on the Docker path and the container itself is sound → diagnose inside the container first, do not switch back to local

Output must state: whether the current environment is worth repairing, the reason if not, and the lowest-cost rebuild path if a rebuild is needed.

---

### Step 7: Output Format

#### 1. Project Version Anchor
- Project name + official link
- Recommended commit / tag / release
- Rationale for the choice
- Maintenance status warning (if the project is unmaintained or has a known critical bug, flag it here explicitly)

#### 2. Compatibility Matrix

| Item | Recommended | Notes |
|------|-------------|-------|
| OS / Architecture | | |
| Python | | |
| PyTorch | | |
| CUDA / MPS / CPU | | |
| Core framework | | |
| High-risk dependencies | | |
| Pre-built package availability | | |

#### 3. Recommended Installation Path
Output in layers. Each command must include a brief note on its purpose.

1. If the repo uses git submodules or Git LFS, place initialization here as the first step (`git submodule update --init --recursive` / `git lfs pull`)
2. Base environment setup
3. Deep learning backend (PyTorch + backend)
4. Core framework installation
5. High-risk dependency installation
6. Project itself
7. System-level dependencies (if applicable)

If multiple platform paths exist, provide each separately:
- Docker path
- Local path
- Windows-specific handling (if applicable)
- Apple Silicon-specific handling (if applicable)
- Multi-GPU / distributed extras (if applicable)

**Dependency trimming**: Trim dependencies to match the user's target run mode. Do not install training-only dependencies for an inference-only user. Do not install serving dependencies for a research user. If run mode is unknown, default to the full set and annotate which items can be removed.

#### 4. Asset Checklist and Prerequisites
If the project requires pretrained weights, datasets, external model files, or gated resources, list each one:

- Asset name and purpose (training / inference / evaluation / benchmark)
- Where to get it (official link / mirror / platform)
- Whether login / Token / permission request / License agreement is required
- Whether it is strictly bound to a specific source version, config file, or checkpoint
- Checksum verification: if the project provides a checksum, verify after download; if not, at minimum verify file size and extracted directory structure

If an asset is not publicly accessible, the link is broken, or access conditions cannot be met, flag it explicitly and state which verification layer it will block.

#### 5. Mirror / Proxy Recommendations (only when triggered)
- pip mirror
- conda mirror
- git clone acceleration / mirror
- Model weights / dataset download mirrors
- Note: this only addresses the network layer — it does not change version logic

#### 6. High-Risk Warnings
**Cover only the risks relevant to the current recommended path and its fallback. Do not list warnings for irrelevant platforms or paths.**

Must explicitly list:
- Which dependencies have no official wheel for the current platform and may fall back to source compilation
- Which versions must not be mixed
- Whether a `constraints.txt` is needed
- Whether `pip install -U` must be avoided (arbitrary upgrades break the version intersection)
- If the project is unmaintained: long-term maintenance risk and known viable alternatives

#### 7. Verification Plan

Verification has two levels. **L1 is this skill's responsibility and must be completed. L2 is research reproduction — the user decides whether to pursue it.**

---

**L1: Runs Correctly (required)**

*Environment layer*
```python
import sys, torch
print(sys.version)
print(torch.__version__)
print("CUDA:", torch.cuda.is_available())
try:
    print("MPS:", torch.backends.mps.is_available())
except AttributeError:
    print("MPS: not supported in this torch version")
```

*Framework layer*
- Import the core framework and print its version. No errors = pass.

*Project layer*
- Project code is importable with no missing package errors
- Required assets (weights, config files) load correctly with correct paths
- Run verification using this priority order:
  1. Project's own demo script / official sample inference (use this first — do not skip it)
  2. If none exists, run a single-batch forward pass
  3. If that is also not possible, construct a minimal synthetic input
- Confirm the actual compute device in use matches expectation (GPU / MPS / CPU)
- If the project writes to an output directory, confirm write permissions are working

**L1 fully passing = deployment successful. This skill's goal is met.**

---

**L2: Research Reproduction Verification (optional, user-driven)**

L2 is outside the scope of environment deployment. If the user wants to match paper numbers, they need to independently verify:
- Random seeds, evaluation config, and dataset split match the paper
- Checkpoint version strictly matches the code version
- Hardware precision differences (bf16 / fp16 / fp32) and their effect on results

**L2 numbers not matching does not mean the environment is broken.** Incomplete paper configs, floating checkpoint versions, and unlocked dependencies on the author's side are all common causes. Do not send the user back to reinstall the environment until all of the above have been ruled out.

#### 8. Handling Verification Failures

The following applies to L1 failures only. L2 number mismatches are not environment failures and are not handled here.

| Failure layer | Check first | Where to go back |
|---------------|-------------|------------------|
| Environment layer | CUDA driver version, PyTorch build type (cpu / cu118, etc.) | Back to Step 4, recompute version intersection |
| Framework layer | Framework version vs. PyTorch compatibility matrix | Back to Step 5, try a different install path |
| Project layer | Missing package errors, asset paths, config file paths, run arguments, output dir permissions | Investigate project first, then consider environment |
| Asset layer | Download link, access permission, Token, checksum, extracted directory structure | Fix asset acquisition first, then return to the relevant verification layer |
| Repeated failure | Assess whether the environment is contaminated | Recommend rebuild — go to Step 6.2 decision |

#### 9. Archiving and Portability Check

Once installation succeeds, save immediately:

```bash
# Conda environment (strip platform-specific build hashes for portability)
conda env export --no-builds > environment.yml

# pip packages (separate record — conda env export does not fully capture pip-installed packages)
pip freeze > requirements_pip.txt

# Project version anchor
git rev-parse HEAD > commit_hash.txt
```

Also save:
- The verification script
- `ENV_NOTES.md` (document any issues encountered, fixes applied, and deviations from official documentation)

**Archive note**: `conda env export --no-builds` + `pip freeze` is useful for reference and rollback, but is not a strong reproducibility guarantee. The reason: neither locks the full dependency resolution tree. At a different point in time, a rebuild may pull in different transitive dependency versions. For stronger reproducibility guarantees, use `conda-lock`, `uv pip compile`, or the project's own lockfile if available.

**Portability check**: After archiving, reinstall from the archive on a different clean machine / new container / fresh conda environment and run the verification script. Passing there too = archive is valid.

---

## Special Cases

### Windows
Additional checks:
- MSVC / Visual Studio Build Tools version
- Path length limit (long path support must be enabled)
- Behavior differences across PowerShell / cmd / Git Bash
- Symlink permissions (editable installs may fail)
- Some packages have no Windows wheel and require MSVC to compile rather than gcc

### Apple Silicon
Additional checks:
- Whether the core framework officially supports MPS
- If not, whether CPU fallback is the only option (state the performance implications clearly)
- Whether any x86_64-only dependencies are present
- Rosetta mixed-arch installs are not recommended — they produce hard-to-diagnose architecture conflicts
- For Docker: confirm whether the official image provides `linux/arm64`

### Linux Server Environments
Additional checks:
- Distribution version (Ubuntu / Debian / CentOS / RHEL, etc.)
- Whether `glibc` / ABI baseline meets the manylinux requirements for official wheels
- Whether binary compatibility issues exist on older distributions
- Whether the system Python and conda Python are clearly isolated from each other

### Multi-GPU / Distributed Training
Additional checks:
- NCCL version compatibility with CUDA version
- Gloo backend (fallback for CPU-based distributed)
- `torch.distributed` launch command (`torchrun` vs. `torch.distributed.launch`)
- Known failure modes when single-GPU works but multi-GPU does not (NCCL timeout, uneven memory allocation, etc.)

---

## Response Rules

1. In output, lead with the conclusion (what is recommended and why), then give the installation steps. This is a formatting rule for output — it does not affect the workflow execution order.
2. All version recommendations must cite an official source. Never give a version number from memory alone.
3. Every installation command must include a note on what it does and why.
4. Every high-risk point must include an alternative or fallback path.
5. All output must be directly executable or directly archivable by the user.
