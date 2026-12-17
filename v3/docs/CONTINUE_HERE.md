# Continue EdgeVision after the 27 October audit

Your Drive records show the pilot is complete (24/24). Do not rerun it. Confirmation has two complete models and W32 at epoch 35/60 in the audit snapshot. All existing training source bytes, checkpoints, data splits and plan settings are preserved.

## Simplest continuation in your existing notebook

1. Let any current training cell finish or stop it. Use one runtime writing this campaign.
2. Rerun the Drive mount and code-mirror cells (steps 1–2). The mirror copies the new helpers from `MyDrive/EdgeVision_research_kit_v3_20261007` into `/content/EdgeVision_research_kit`.
3. Use the updated runner notebook in that code folder, or execute the following cell in your existing notebook. It completes ONE pending model rather than starting the entire remaining matrix:

```python
import os, signal, subprocess, sys
from pathlib import Path
os.chdir('/content/EdgeVision_research_kit')
root = Path('/content/drive/MyDrive/EdgeVision/research_v3/confirm_v1')
command = [sys.executable, '-u', 'campaign_control.py', 'run',
           '--root', str(root), '--max-jobs', '1']
process = subprocess.Popen(command, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True,
                           start_new_session=True,
                           env={**os.environ, 'PYTHONUNBUFFERED': '1'})
try:
    for line in process.stdout:
        print(line, end='', flush=True)
    returncode = process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)
except KeyboardInterrupt:
    os.killpg(process.pid, signal.SIGTERM)
    process.wait()
    raise
```

Use `--max-jobs 0` for the whole remaining queue. This removes the artificial 40-minute timer, not Colab's own limits. Every completed epoch still saves. No process is promised to continue after a Colab termination.

The preflight checks recorded torch/torchvision/NumPy versions, source hashes, accelerator kind and existing checkpoint-file presence BEFORE loading or downloading CIFAR. It also logs each launch and blocks a detected duplicate writer. It does not automatically install packages, alter checkpoint metadata, remove scientific safeguards, or migrate a CPU run to GPU.

## If the environment does not match

Your saved environment is Python 3.13.16, torch 2.11.0+cpu, torchvision 0.26.0+cpu and NumPy 2.1.3 on CPU. Restore the saved compatible package environment, restart the runtime, then rerun setup. Use the matching CPU wheels from the appropriate official PyTorch distribution; verify availability for your Python/runtime before installing. This audit did not install or validate a restoration environment. Do not blindly upgrade packages or remove the source/version checks.

A new GPU/software environment should use a separately labeled campaign and a documented protocol. It cannot be described as a bitwise continuation of these CPU trajectories. Ask for an explicit compute-budget redesign if the existing CPU plan is too expensive; do not silently overwrite its plan or mix new runs into its seed means.

## How long step 7 takes

The full plan is 80 model-training runs × 60 epochs, not an 80-minute or 40-minute task. Based on the pilot histories and the three available full-data timing records, the remaining matrix is roughly **90–140 active CPU hours** on similar hardware. This is a planning range, not a guaranteed completion time. It assumes comparable CIFAR-100 costs and a 3.3–5× full-data/pilot epoch cost; it excludes downloads, startup, checkpoint I/O and terminated sessions. See `eta_estimate.json` in the audit bundle for the arithmetic.

- Four active hours/day: about 23–35 training days, plus overhead.
- Eight active hours/day: about 12–18 training days, plus overhead.
- Ideal continuous execution: roughly 4–6 days, but free Colab continuity is not guaranteed.

The next unfinished W32 run had 25 epochs left at about 97.5 seconds/epoch: around **41 minutes of training/validation**, plus setup and saving. This is a more useful immediate milestone than waiting for all 80 jobs in one sitting. The original matrix is large for CPU-only school-time sessions; finishing it is not a prerequisite for every useful research conclusion, but changing the active scientific plan requires an accurately documented new scope.

## Read results without retraining

```python
subprocess.run([sys.executable, 'validated_analysis.py', '--root', str(root)], check=True)
```

Outputs go to `root/analysis_verified`. Validation and final test stay separate; incomplete runs do not enter seed comparisons. The original `analysis.py` command now delegates to this checked analyzer.

## Final test and controlled benchmarks

Only after every planned confirmation run is complete:

```python
subprocess.run([sys.executable, 'campaign_control.py', 'test', '--root', str(root)], check=True)
```

New benchmark helper:

```python
subprocess.run([sys.executable, 'benchmark_controls.py',
                '--run', str(root/'CIFAR10'/'seed_42'/'W8_CE')], check=True)
```

Its default uses validation only and compares unfused FP32, fused FP32, and fused INT8. The new PyTorch benchmark must pass its fusion-equivalence/conversion checks in your target runtime before its output is treated as research evidence. Add `--evaluate-test` only after the explicit final-test stage; the helper checks the complete matching campaign and its test-opened marker.

The audit did not run any new model training, open v3 test data, or execute INT8 conversion. It did execute the JSON analysis and dataset-free controller/queue checks.
