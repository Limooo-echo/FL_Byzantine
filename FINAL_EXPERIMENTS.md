# Reproducing the final experiments

The queue runs 100-round simulations on one GPU. Each child owns its own CUDA
context. A configuration has one ID and can contribute to several tables.
The original midterm summaries under `results/` are kept for comparison.
Use a separate, empty directory for a new experiment.

## Setup

The server used Python 3.12.3, PyTorch 2.5.1+cu124, NumPy 2.1.3, SciPy 1.14.1,
Matplotlib 3.9.2 and an RTX 4090. Install a compatible PyTorch build first.
The Linux queue uses a nonblocking file lock. Analysis and tests also run on
Windows. From the repository root, in a Python environment with PyTorch:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p archive/{configs,data,logs,summaries}
cp results/tuning.json configs/*.json archive/configs/
python scripts/prepare_data.py --data-dir archive/data
python scripts/build_manifest.py --out archive/manifest.json --data-dir archive/data --add-tuning
```

If direct download is unavailable, copy the four Fashion-MNIST IDX gzip files
into the data directory and append `--offline` to the preparation command.
Dataset checksums are verified before training. Keep this directory free of
alternative copies in `FashionMNIST/raw`. The production deployment used
`--data-dir data` with a symlink to the same four files and a sibling archive.
Use those literal relative paths when reproducing IDs.

## Calibration and launch

Run on an idle GPU. The first command compares synchronized five-round CNN
trials after warmup. Their checkpoint density is higher than in long runs.
Use the steady-state queue rate to estimate remaining time. The second command
compares independent 30 × 421642 synthetic updates with 20 warmups and 100
recorded repetitions per method and timing scope.

```bash
python scripts/benchmark_gpu.py --data-dir archive/data --out archive/benchmark_gpu.json
python scripts/benchmark_aggregation.py --out archive/summaries/benchmark_aggregation.csv
# Set the allocation end in local time with the UTC offset, e.g. 2026-12-21T19:24:00+08:00.
: "${DEADLINE:?Set DEADLINE for this allocation}"
nohup python -u scripts/run_queue.py --root archive --deadline "$DEADLINE" \
  --reserve-minutes 45 >archive/logs/training.log 2>&1 </dev/null &
```

Check `archive/status.json` and `archive/logs/events.jsonl`. Use `--jobs N` for
a manual override. At most one supervisor may write an archive. A process or
GPU failure gets one retry. Numerical divergence is a recorded outcome.
The supervisor stops dispatching near the cutoff and enforces a hard compute
stop 45 minutes before the deadline. It does not stop or renew the rental.

For recovery, reissue the same queue command after confirming the old process
has exited. Completed results are validated and skipped. Interrupted jobs start
from round one. Preserve the source snapshot, input data, manifest and environment
as originally deployed. Use a fresh archive after a change in source or device.
The supervisor validates the code and environment and uses atomic result writes.

## Design and reuse

| Priority | Content | Additional distinct runs |
|---|---|---:|
| P1 | A–E, matched step scaling, learning rates and label diagnostics | 60 |
| P2 | Standard scaling, eight defenses and four attack conditions | 87 |
| P3 | Remaining original midterm configurations | 288 |
| P4 | F1 raw copying for capped Krum, F2 independent seeds | 203 |
| P5 | F3 cap sensitivity and F4 moderate skew | 96 |
| P6 | F5 partial participation, F6 sensitivity and F7 critical attack | 69 |
| P7 | Optional F8 validation grid after all preceding priorities | 20 |
| P8 | F8 frozen winners on seeds 55–57 | 48 |
| P9 | F10 fixed-radius norm clipping, four conditions on seeds 42–54 | 52 |
| P10 | F9 two copying protocols, eight methods on seeds 45–54 | 160 |
| P11 | F11 half and double the norm threshold, four conditions on seeds 42–44 | 24 |

P1–P3 contain 435 unique runs. The 372 midterm entries use 324 unique runs.
P1–P6 contain 803 configurations after reuse, including six partial participation
runs already present in the original stage 3. The optional grid reuses four
existing trials. With `--add-tuning` the initial manifest has 823 tasks.
After these finish successfully, validation accuracy alone selects the best
rates and the supervisor appends 48 runs, for 871 total. Without the option,
the manifest ends after P6. Omit P7/P8 from the main comparison.

The midterm uses the submitted `results/tuning.json`. Its validation choices came
from one seed (42) and six combinations per context. The common-rate comparison
uses local 0.05 and server 1.0. Step scaling is raw, standard 5/E or capped at
2.5. The primary comparison is capped minus standard Krum under Dir(0.1),
heterogeneous steps, full participation and six sign-flip attackers. Keep
exploratory seeds 42–44 separate from paired seeds 45–54. Report the latter
with a paired 95% t interval and the actual number of pairs. A cap sweep is
sensitivity analysis. Use the prespecified cap in the main comparison.

For step-aware copying the malicious raw upload is the target input divided
by the attacker's actual scaling factor. Raw copying ignores scaling. Selection
and diagnostic comparisons use the actual aggregator inputs. For momentum,
apply the same per-client EMA with coefficient 0.9 to local updates before
the attack. Clients retain state across absence. First-round state is zero.
Centered clipping starts at zero and carries the previous aggregate to the next
round. The radius is the median initial distance times the configured multiplier,
floored at 1e-8 and held fixed through three iterations. This is a project-specific
radius rule. Bucketing uses a fresh deterministic permutation per round and
averages adjacent pairs, including a possible final singleton. Krum needs
more than 14 buckets, so 27-participant Bucket-Krum is excluded.

Dropout uniformly samples 27 of the 30 clients. With 6 designated attackers the
expected malicious fraction is 20%. The maximum 6/27 occurs only with all six
present. Diagnostics use the executed rounds of each run. The original 10%
divergence score is retained for accuracy. Artificial recalls and Macro-F1
are excluded. Per-step selection denominators count actual participating
honest client-rounds. Bulyan's candidate and coordinate contributions are
reported separately. Classes are globally balanced, while local label shares vary.

## Course baseline and white-box follow-up

The supplement brings the total to 1,107 distinct training configurations.
It uses its own supervisor and manifest in `archive/additional`. Run this
from the same working directory as the primary queue once the clean Mean
reference (seed 42) is present in the primary checksums. The process waits
for the main queue to finish, times norm clipping on the idle GPU, and then
starts the supplement using the selected concurrency.

```bash
mkdir -p archive/additional/logs
nohup python -u scripts/start_followup.py --root archive --deadline "$DEADLINE" \
  --reserve-minutes 45 >archive/additional/logs/training.log 2>&1 </dev/null &
```

The course baseline follows slide 33 of Chapter 7.6. After the attack and
standard step scaling, apply the following rule independently to every upload.
Here `m` is the number of participants.

```text
factor_i = 1 / max(1, ||u_i||_2 / S)
aggregate = sum_i(factor_i * u_i) / m
```

We average the clipped updates to keep the same server learning-rate scale
as Mean. The center is zero at every round. This operation preserves the
direction of each nonzero input. A malicious upload inside the ball passes
through unchanged. Capped Krum instead bounds the step-based multiplier,
and centered clipping uses a moving center and an adaptive radius.

The default S = 0.3332323431968689 is the median of 3,000 normalized input
norms in the clean seed-42 Mean run under strong skew and heterogeneous steps.
The computation uses no attack outcomes or accuracy values. The follow-up
manifest records the reference ID, SHA-256, observed median and frozen S.
Replays use the frozen S even if their observed median differs. Only F11
varies S. Each run records the actual factors and radius for verification.

F9 reuses the F2 clean runs and fills in both copy conditions for the original
eight common-rate methods. F10 adds a ninth common-rate method, giving
11 configurations when raw and capped Krum are included. The supplemental
comparisons were added after looking at the initial three seeds. F9–F11
are reported separately from the prespecified primary contrast.

## Transfer, validate, and analyze

Use an SSH host entry with a verified server key and existing authentication.
The following example is for the local analysis computer. Keep both key files
and all raw records outside Git. Specify the remote Python path if necessary.

```bash
python scripts/sync_archive.py --host "$SSH_TARGET" --port "$SSH_PORT" \
  --key "$SSH_KEY" --known-hosts "$KNOWN_HOSTS" --root archive \
  --remote "$REMOTE_ARCHIVE" --python "$REMOTE_PYTHON" \
  --watch-until "$DEADLINE" --interval 900 --analyze
# Start this second watcher in a separate terminal when using the supplement.
python scripts/sync_archive.py --host "$SSH_TARGET" --port "$SSH_PORT" \
  --key "$SSH_KEY" --known-hosts "$KNOWN_HOSTS" --root archive/additional \
  --remote "$REMOTE_ARCHIVE/additional" --python "$REMOTE_PYTHON" \
  --watch-until "$DEADLINE" --interval 900 --analyze --analysis-root archive --wait-for-main
```

Omit `--watch-until` and `--wait-for-main` to sync once. The watcher verifies SHA-256 digests and
uses an allowlist of metadata and manifest-listed result IDs. Keep one watcher
per local directory. If the computer sleeps, reconnect and synchronize again.
Prepare `archive/data` locally with the same four input files for verification.
Run these commands on a consistent local snapshot:

```bash
python scripts/verify_archive.py --root archive
python scripts/verify_archive.py --root archive/additional
python scripts/summarize_results.py --root archive
python analyze_selection.py --root archive
python scripts/compare_midterm.py --root archive
python plot_final.py --root archive
```

Add `--require-complete` to the verifier for final acceptance. Optional
`--source .` checks the exact deployed source bytes, including line endings.
Inspect `summaries/overview.md`, `diagnostics/overview.md`, `summaries/coverage.csv`,
`summaries/paired_effects.csv` and `figures/index.json`. Missing measurements
stay blank. Each archived result records its source hash, configuration,
pairing metadata and observed history. Match results across devices at the
configuration level, since floating-point trajectories can differ.

The analysis joins the two disjoint manifests in memory. See
`summaries/midterm_reproduction.md` for the 124 comparisons with the old tables,
`summaries/whitebox_effects.csv` for within-method protocol differences, and
`summaries/norm_clip_effects.csv` for clipping versus the three references.
All differences use percentage points. Intervals for the secondary comparisons
are unadjusted for multiple testing. Seed-level pair IDs are retained in the
companion tables. Missing or mismatched runs cannot fill a pair.

## Compact results for the full design

After both queues and the analysis commands have finished, run:

```bash
python scripts/export_final.py --root archive --out archive/final
```

This command verifies both raw archives, the independent seed roster,
the 117 protocol pairs, the 156 clipping contrasts and all 14 plots. It
copies the lightweight artifacts and provenance. The Chinese narrative
and the four-page PDF in the repository are separate editorial summaries.
The full coverage table indexes 1,107 distinct runs. The common tables
contain 1,039, with the 20 additional validation-only runs and 48 tuned
evaluations kept separate. The 24-row validation grid reuses four clean
controls. Never concatenate the grid with the common tables as new runs.
