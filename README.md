# Topic 18: Byzantine-Robust Aggregation in Heterogeneous FL

A small PyTorch simulator for Fashion-MNIST, 30 equal-size clients, a two-layer
CNN without BatchNorm, and 100 communication rounds. All accuracy and recall
values in per-run JSON are fractions; summary tables use percentages.

**Final experiments.** See [the GPU queue and reproduction guide](FINAL_EXPERIMENTS.md)
for capped normalization, random bucketing, centered clipping, fixed-radius
norm clipping, client momentum and selection traces. The full design contains
871 base runs and 236 follow-up runs, including 10 paired validation seeds.
The original midterm tables are in `results/stage1`, `results/stage2` and
`results/stage3_preview`.

**期末结果** · [四页中文简报](results/final/FL_Byzantine_Results_CN.pdf) ·
[主要结论与数据索引](results/final/README.md) ·
[10 个种子独立验证](results/final/figures/fig13_validation.pdf) ·
[范数裁剪与阈值敏感性](results/final/figures/fig14_norm_clipping.pdf)

## Files and proposal mapping

- `src/model.py`: the specified CNN and flat parameter helpers.
- `src/data.py`: direct IDX download/read (no torchvision), normalization,
  stratified 54,000/6,000 train/validation split, separate 10,000 test examples,
  and equal-capacity IID/Dirichlet partitions.
- `src/aggregators.py`: mean, symmetric coordinate median, Krum, Bulyan,
  step normalization, and CUDA-synchronized aggregation timing.
- `src/attacks.py`: sign flipping and normalized/raw-space white-box copying.
- `src/metrics.py`: exact empirical gradient dissimilarity, aggregation error,
  update dispersion, loss, accuracy, per-class recall, and macro F1.
- `src/fl_trainer.py`: configuration, independently seeded schedules, local SGD,
  server updates, and structured experiment logs.
- `run_experiments.py`: validation tuning, experimental stages, resume, paired
  summary tables, and server learning-rate sensitivity experiments.
- `tests/test_core.py`: synthetic numerical and integration tests.

## Install and test

Use Python 3.10+ and a suitable CPU/CUDA PyTorch installation:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Tests use synthetic data, one CPU thread, and never download Fashion-MNIST.
They exercise full 54,000-index partition capacities without loading images.
The two-round integration test uses a small linear model so numerical and
pairing checks stay fast; a separate test checks the actual CNN architecture.

## Reproduce the three midterm stages

Use a fresh output directory with the saved validation choices. The commands
below give the original 108, 144 and 120 stage entries before cross-stage reuse.

```bash
mkdir -p experiments/midterm
cp results/tuning.json experiments/midterm/
python run_experiments.py --stage stage1 --results-dir experiments/midterm --device cuda --resume
python run_experiments.py --stage stage2 --results-dir experiments/midterm --eta-s-scales 0.5 2 --device cuda --resume
python run_experiments.py --stage stage3_preview --results-dir experiments/midterm --device cuda --resume
```

Use `--device cpu` when needed. Data download happens only on an actual run.
Examples are preloaded on the chosen device, and local batches use direct
tensor indexing. Full experiments and exact gradient checkpoints are costly;
the commands above intentionally run the complete project, not smoke tests.

The original 120 validation runs used seed 42, 20 contexts and the Cartesian
product of `--eta-l-grid 0.01 0.05 0.1` and `--eta-s-grid 0.5 1`. To repeat
that search, run `--stage tune --seeds 42` with both grid options in a separate
results directory. Generic CLI defaults select a different, 360-run grid.
Test accuracy is logged for reporting. Selection uses final validation accuracy.

- Stage 1: 108 runs, three partitions × f=0/3/6 × four aggregators × three seeds.
- Stage 2: 96 primary runs and 48 sensitivity runs. The 0.5× and 2× multipliers
  apply to normalized heterogeneous clients for both clean and attacked runs.
  The primary group supplies the 1× result.
- Stage 3 preview: 120 runs. Both normalization settings are tested for dropout
  (27 participants) and for normalized-space versus raw-space copying, with
  clean reference runs for every condition.

Stages use `results/tuning.json`; missing tuning is an error. For a development
run only, use `--allow-untuned --num-rounds 2 --seeds 42` to use eta_l=0.01 and
eta_s=1. Store short-run tuning in a separate `--results-dir` so it cannot be
mistaken for the final 100-round tuning results.

## Definitions and reproducibility

Clients upload parameter changes `v_i = w_i - w_t`. Plain SGD uses exactly
`E_i` batches (not epochs), each of 64 examples, cycling through independently
shuffled client indices. The server adds `eta_s * aggregate` to its parameters.
Homogeneous clients take 5 steps; heterogeneous clients have fixed, randomly
assigned 1/5/9 steps, with 10 clients of each type. Step normalization is
`u_i = (5/E_i) v_i`.

Independent seed streams control the validation split, partition, model
initialization, step assignment, malicious IDs, participant subsets, and
client/round mini-batches. None depends on aggregator, attack, or learning rate.
Malicious sets are nested as f grows. Every run records the full schedule and
SHA-256 hashes of its initial parameters and partition. Clean runs with the
same f retain the same designated malicious set; `attack="none"` simply does
not alter their uploads. Stage clean references use f=0 as requested; changing
f does not change the other random choices. Reproducibility is intended for
the same software/device; GPU and CPU arithmetic need not be bitwise equal.
Aggregation wall-clock times are naturally nondeterministic.

Dirichlet preferences are adjusted by iterative proportional fitting to exact
row and class capacities, then integer residual slots are assigned to recover
both margins exactly. These capacity-constrained proportions are not independent
Dirichlet draws anymore. Every client has 1,800 examples, and each class has
5,400 examples across clients. Actual skewness is recorded with each result.

Krum requires `m > 2b+2`. Bulyan checks `m >= 4b+3` on the original input,
then uses the requested shrinking-pool Krum scores with `m_remaining-b-2`
neighbors; it does not reapply standalone Krum admissibility inside selection.
The final b=1 selection has zero neighbors and resolves ties by input order.
For b=0, Bulyan is the mean. Coordinate-distance ties also use stable input
order. With b=6, dropout to m=27 reaches Bulyan's admissibility boundary.

Normalized-space copying selects the farthest honest vector in the actual
aggregator input space and rescales its raw uploads for each attacker's E_i.
After normalization, malicious inputs equal the target to floating-point
tolerance (round-trip scaling is not promised bitwise exact). Raw copying
ignores these scales and generally produces distinct normalized vectors.

`train_loss` is the sample-weighted mean of pre-SGD mini-batch losses over all
participating clients. `cum_samples` counts all processed training examples,
including repeated passes and malicious local training. Aggregation error
and dispersion use participating honest inputs before the server update.
`zeta2` uses **all** designated honest clients, every local training example,
at the updated global model every 10 rounds and at the final round. It is
an exact empirical full-data gradient calculation, subject to floating-point
arithmetic, rather than a mini-batch gradient estimate. Checkpoint zeta2 values
are averaged in the summary. Prediction metrics evaluate the updated model.

## Outputs

Each completed run is atomically written under `results/<stage>/`. Filenames
hash the complete configuration. `--resume` skips completed matching JSONs;
it restarts interrupted runs from round 1, not from an intermediate model.
Keep separate results directories after changing source code or dataset files:
the configuration hash is not a source/data version hash.

Each stage writes `summary.json` and `summary.csv` with seed means and sample
standard deviations. `Acc_clean` is the same aggregator's f=0 test accuracy;
`Acc_attack` is the row's test accuracy (also for clean rows);
`Delta_atk = Acc_clean - Acc_attack` and
`Gap_to_CleanMean = clean Mean accuracy - row accuracy`, in percentage points.
Pairs match partition, system mode, normalization, dropout, sensitivity scale,
and seed. Each aggregator uses its own validation-selected learning rates.
Tables also include minimum class recall, mean aggregation error, mean zeta2,
and aggregation time in milliseconds. Dropout and white-box groups are reported
separately from server-rate sensitivity groups.
