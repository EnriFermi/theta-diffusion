# Where every number of the post comes from

One row per number (or group of numbers) of the post "Diffusion and optimization have more in common than meets the eye", with the command of this repository
that computes it and the file it writes. Commands are run from the repository root; `docs/REPRODUCE.md` gives the order,
the downloads and the run times.

How to read the columns:

- **Command**: the command of this repository. Where the log of the original run did not record the command line, the
  command was rebuilt from the settings the program printed and from the result file name; such rows are marked
  *(rebuilt)*.
- **Output**: the file the command writes. Files marked *(shipped)* are included in `results/`, so the number can be
  recomputed from them without a GPU. The shipped files were written by earlier versions of these programs with the
  same computation: the curve files `*_curves.pt` are the primary data; the JSON files are summaries and lack some
  fields that the current programs add (for example `variant` and `permute` of `through_denoiser.py`).
- Steps to a target are always "first check (every 10 steps) at or above the target", median over runs, with runs that
  never get there counted as infinity; "A / B" means held-out training images / test images.
- Checkpoints: `node_26295` is the 300M denoiser, `base_16x64` the 30M one (`runs/<name>/checkpoint.pt`, download links
  in `docs/REPRODUCE.md`).

Seed ranges: 3001-3016 exploration and controls (CIFAR-10), 5001-5032 choice of settings (held-out CIFAR-100 tasks),
4001-4050 final CIFAR-10 (also the controls on the reporting runs), 6001-6032 final held-out tasks, 9001-9032 final
SVHN, 7001-7050 and 8001-8032 the final protocol on fresh seeds (CIFAR-10, held-out classes), 1001-1010 the figure
"Plan A stalls", 2001-2010 the reproduction of the authors' numbers.

Figures are named by their titles in the post: "The race to 66%" and "Move the finish line" (main result), "Plan A
stalls", "How much denoising?" (noise level), "A fixed budget of steps, with and without a decaying step", "Take it
apart" (controls), "Time to 66% on CIFAR-10" (cost of a step).

The tables that are counted from shipped curve files but not by `src/make_post_data.py` (fresh seeds, controls on the
reporting runs, fixed budget, pretrained start) are printed by `python src/protocol_tables.py` (CPU, about 30 seconds).

## Main result: figures "The race to 66%" and "Move the finish line", section 4, appendix B

All numbers in this block are printed by `python src/make_post_data.py` from the shipped curve files and stored in
`results/post_data.json` (cells: task / method / part / threshold). It takes about 30 seconds on a CPU (most of it the bootstrap intervals) and needs the full installation, because it
imports `benchmark.py`.

| Post | Value | Command that makes the curves | Output |
|---|---|---|---|
| Lead, sections 1 and 4 | 905 steps to 66 % (CIFAR-10, test images, 50 of 50 runs); 875 on held-out images | `python src/through_denoiser.py --run node_26295 --level 0.4 --lr 0.075 --seeds 4001 4050 --steps 4000 --tag final` *(rebuilt)* | `results/through_denoiser_node_26295_level0.4_adam0.075_final_curves.pt` *(shipped)* |
| Lead, sections 1 and 4 | 2,175 for the tuned baseline (46 of 50 runs reach 66 % within 3,000 steps); 2,025 on held-out images | `python src/latent_adam.py --no-model --lr 0.05 --average 0.98 0.99 --seeds 4001 4050 --steps 3000 --tag final98` *(rebuilt)*, row "0, average 0.98" | `results/latent_adam_authors_lr0.05_final98_curves.pt` *(shipped)* |
| Appendix B | 2,860 steps (34 of 50) without averaging | same run, row "0" | same file |
| Lead, section 4 | 2.40x fewer steps; 3.1x fewer than the published 2,822 | ratio of medians 2,175 / 905; 2,822 / 905 | `post_data.json` |
| (if quoted) | 95 % bootstrap intervals of the ratio over the runs of one task: CIFAR-10 2.26-2.52, held-out tasks 2.04-3.40, SVHN 1.98-2.43 | `ratio_interval` in `src/benchmark.py`, used by `src/make_post_data.py` (10,000 resamples, seed 0) | `post_data.json` |
| Appendix B | 875 vs 2,025 on held-out images (2.31x) | the two rows above, part "val" | `post_data.json` |
| Section 4 | 915 steps with the fixed-length step | `python src/through_denoiser.py --run node_26295 --level 0.4 --rule chunks --lr 0.018 --seeds 4001 4050 --steps 4000 --tag final` *(rebuilt)* | `..._chunks0.018_final_curves.pt` *(shipped)* |
| Section 4 | 1,190 steps for the 30M denoiser | `python src/through_denoiser.py --run base_16x64 --level 0.4 --lr 0.075 --seeds 4001 4050 --steps 4000 --tag final` *(rebuilt)* | `through_denoiser_base_16x64_level0.4_adam0.075_final_curves.pt` *(shipped)* |
| Section 4 | ratios 3.2x / 2.4x / 2.2x at 50 / 66 / 68 % | from the two CIFAR-10 runs above | `post_data.json` |
| "Move the finish line", caption | 2.1 to 3.2 times fewer steps at every target on all three tasks | ratios of the 300M Adam row against the baseline over all thresholds: CIFAR-10 2.18-3.20, held-out tasks 2.34-3.07, SVHN 2.14-2.23 | `post_data.json` |
| Section 4 | spread after 1,000 steps 0.6 vs 4.2 points; slowest of our runs 1,160; fastest baseline run 1,750 | from the same CIFAR-10 curves (standard deviation over runs; slowest / fastest crossing) | `post_data.json` |
| Section 4 | held-out tasks: 325 vs 840 steps to 60 %; 68.9 % vs 68.4 % after 2,000 steps | `python src/through_denoiser.py --run node_26295 --level 0.4 --lr 0.075 --heldout --seeds 6001 6032 --steps 4000 --tag final` *(rebuilt)*; `python src/latent_adam.py --no-model --heldout --lr 0.05 --average 0.98 0.99 --seeds 6001 6032 --steps 3000 --tag final98` *(rebuilt)* | `..._heldout_final_curves.pt`, `latent_adam_authors_heldout_lr0.05_final98_curves.pt` *(shipped)* |
| Section 4 | SVHN: 450 vs 965 steps to 66 %; 86.6 % vs 83.7 % after 3,000 steps | `python src/through_denoiser.py --run node_26295 --svhn --level 0.4 --lr 0.075 --seeds 9001 9032 --tag final`; `python src/latent_adam.py --no-model --svhn --lr 0.02 --average 0.98 0.99 --seeds 9001 9032 --steps 3000 --marks 100 300 1000 2000 3000 --tag final` (exact) | `..._svhn_final_curves.pt`, `latent_adam_authors_svhn_lr0.02_final_curves.pt` *(shipped)* |
| Appendix B | SVHN targets 20 / 64 / 83 %: baseline accuracy after 300 / 1,000 / 3,000 steps rounded down | written into `src/make_post_data.py` (`TASKS`) | — |
| both figures | all other rows (30M with either step rule, fixed-length step on held-out tasks and SVHN) | the commands above with `--run base_16x64` and/or `--rule chunks --lr 0.018` | the 12 `through_denoiser_*_final_curves.pt` files *(shipped)* |

`make_post_data.py` cuts every curve at 3,000 steps. The through-denoiser runs on CIFAR-10 and the held-out tasks were
4,000 steps long (the result files hold 400 checks); the SVHN runs were 3,000 steps long.

## Section 1 and appendix B: the baseline

| Post | Value | Command | Output |
|---|---|---|---|
| Section 1 | the authors' 7,934 (Adam on weights) and 2,822 (latent optimization) | published numbers, https://weightspacelabs.ai/theta/#res-lopt (seeds 2000-2009) | — |
| Section 1 | our reproduction of the authors' setting: 3,060 steps on seeds 2001-2010 (10 of 10) | `python src/baseline.py --methods weights shell latent --seeds 10` *(rebuilt from the file name; no log)*, method `shell` | `results/baseline_theta-200M_weights_shell_latent.json` *(shipped)* |
| Appendix B | tuning grid on CIFAR-10, seeds 3001-3016: rates 0.04 / 0.05 / 0.065 / 0.08 with no averaging or averaging 0.98 / 0.99 / 0.995; best 0.05 with 0.98, 1,915 / 2,140 | `for lr in 0.04 0.05 0.065 0.08; do python src/latent_adam.py --no-model --lr $lr --average 0.98 0.99 0.995 --seeds 3001 3016 --steps 3000 --tag tune; done` *(rebuilt)* | `results/latent_adam_authors_lr<lr>_tune.json` |
| Appendix B | averaging 0.9 / 0.95 / 0.97 for the two smaller rates | `for lr in 0.04 0.05; do python src/latent_adam.py --no-model --lr $lr --average 0.9 0.95 0.97 --seeds 3001 3016 --steps 3000 --tag tune2; done` *(rebuilt)* | `..._tune2.json` |
| Appendix B | SVHN grid 0.0125 to 0.08, best 0.02 with 0.98 | `for lr in 0.0125 0.02 0.03 0.05 0.08; do python src/latent_adam.py --no-model --svhn --lr $lr --average 0.98 0.99 --seeds 3001 3016 --steps 3000 --marks 100 300 1000 2000 3000 --tag tune; done` (exact) | `latent_adam_authors_svhn_lr<lr>_tune.json` |
| Appendix B | first-moment sweep 0 to 0.97, optimum flat around 0.8-0.9, worth 2-3 % | ours (30M): `python src/through_denoiser.py --run base_16x64 --level 0.4 --lr <lr> --momentum <b>` for b in 0, 0.5, 0.8, 0.95, 0.97 at lr 0.075, and (0.95, 0.1), (0.97, 0.1), (0.97, 0.15); baseline: `python src/latent_adam.py --no-model --lr <lr> --momentum <b> --average 0.98 --seeds 3001 3016 --steps 3000 --marks 100 300 1000 2000 3000 --tag momentum` for b in 0, 0.5, 0.8, 0.95, 0.97 at lr 0.05 and (0.97, 0.08) (exact). The points at 0.9 are the rows "full_30" (1,075 / 1,170) and the tuning grid (1,915 / 2,140) | `..._momentum<b>...json` |

## Section 2: Plan A

| Post | Value | Command | Output |
|---|---|---|---|
| "Plan A stalls" | reverse process as trained (w = 1): 15.4 / 15.5 / 15.4 % after 100 / 300 / 1,000 steps; guidance x6: 29.2 / 29.6 / 29.8 % | `python src/reverse_process.py --run node_26295 --guidance 1 3 6 --lengths 100 300 1000` *(rebuilt; these are the defaults)*, column "test images: end" | `results/reverse_process_node_26295.json` |
| "Plan A stalls" | Adam on Theta latents 26.8 / 39.7 / 54.5 %; Adam on the weights 27.5 / 36.9 / 47.7 % | printed by the same program from `python src/baseline.py --first-seed 1001 --methods weights shell --full --steps 10000` | `results/baseline_curve_theta-200M_{shell,weights}_seeds1001.pt` *(shipped)* |
| Section 2 | hybrid: 1,480 steps (final seeds 4001-4050, test images, 50 of 50) | `python src/latent_adam.py --run base_16x64 --switch 4000 --clock-power 5 --state-average 0.99 --drift-scale 1.67 --seeds 4001 4050 --tag final` (flags exact from the log; --switch rebuilt from the file), row "4000" | `results/latent_adam_base_16x64_power5.0_drift1.67_mean0.99_final.json` |
| Section 2 | hybrid on the exploration seeds 1,435; with the gradient input off 1,615 | `python src/latent_adam.py --run base_16x64 --switch 4000 --clock-power 5 --state-average 0.99 --drift-scale 1.67 --seeds 3001 3016` and the same with `--blind` (seeds rebuilt: the log shows 16 runs) | `results/latent_adam_base_16x64_power5.0_drift1.67_mean0.99.json`, `..._mean0.99_blind.json` |

The Adam step inside the hybrid is 1.67 x 0.03 = 0.05 in latent units.

## Section 3, figure "How much denoising?": the noise level

30M denoiser, Adam step 0.05, CIFAR-10, seeds 3001-3016.

| Level | Value (held-out / test) | Command | Output |
|---|---|---|---|
| 0 | 2,275 / 2,470 | `python src/step_rule_without_denoiser.py --run node_26295 --rule adam --multiplier 1` (4,000 steps; m and d of the 300M checkpoint, as in the original run) | `results/step_rule_without_denoiser_node_26295_adam1.json` |
| 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7 | 2,295 / 2,560; 2,060 / 2,265; 1,550 / 1,665; 1,240 / 1,355; 1,155 / 1,280; 1,215 / 1,360; 2,025 / 2,305 | `python src/through_denoiser.py --run base_16x64 --level <t> --lr 0.05` | `results/through_denoiser_base_16x64_level<t>_adam0.05.json` |

The runs for levels other than 0.4 were made by an earlier one-off program with the same computation; its result at
level 0.4 is the same as that of `through_denoiser.py` (1,155 / 1,280 and the same per-run crossings).

## Section 3 and appendix B: settings chosen on held-out tasks

| Post | Value | Command | Output |
|---|---|---|---|
| Appendix B | noise level 0.3 / 0.4 / 0.5, Adam step 0.035-0.15, fixed step length 0.009-0.035, on 32 held-out tasks (seeds 5001-5032); chosen 0.4, 0.075, 0.018 | `python src/through_denoiser.py --run <base_16x64 or node_26295> --level <t> --lr <s> [--rule chunks] --heldout --seeds 5001 5032` *(rebuilt)* | `results/through_denoiser_<run>_level<t>_<rule><s>_heldout.json` |

## Figure "A fixed budget of steps, with and without a decaying step"

Both methods decay their step by a cosine to zero over T steps (`--decay`; the run is T steps long), and the measure is
the mean test accuracy at the end of the run, over the 16 exploration runs (CIFAR-10, seeds 3001-3016). For the
baseline every cell is the better of its two rows, no averaging and averaging 0.98 (they differ by at most 0.3
points). Printed by `python src/protocol_tables.py`; all files *(shipped)*.

| T | baseline: 0.02 | 0.03 | 0.05 | 0.08 | 0.12 | ours (300M, Adam): 0.035 | 0.05 | 0.075 | 0.11 | 0.16 |
|---|---|---|---|---|---|---|---|---|---|---|
| 600 | 46.6 | 47.8 | **47.9** | 40.5 | 27.5 | 57.6 | 59.4 | **60.9** | 60.6 | 53.5 |
| 900 | 51.5 | 52.8 | **54.0** | 47.3 | 31.7 | 60.9 | 62.8 | **64.2** | 64.2 | 58.0 |
| 1,200 | 54.5 | 56.4 | **58.0** | 53.4 | 36.0 | 63.0 | 64.7 | **66.0** | 65.9 | 61.8 |
| 1,500 | - | - | - | - | - | - | 66.0 | **67.2** | 67.2 | - |
| 1,800 | 58.5 | 60.7 | **62.6** | 56.3 | 44.4 | 65.6 | 67.0 | **68.1** | 68.1 | 65.7 |
| 2,400 | - | 63.4 | **65.3** | 62.0 | - | - | - | - | - | - |
| 3,000 | - | 65.2 | **66.8** | 61.0 | - | - | - | - | - | - |

The best step of each method is inside its grid at every T (0.05 and 0.075, the steps of the main comparison; at
T = 1,500, where only three steps of ours were run, 0.075 and 0.11 give 67.23 and 67.21 %); the
first grids (baseline 0.05-0.12, ours 0.075-0.16) had the baseline's best step at the lower edge and were extended
downwards. At equal budget ours ends 5.5-13.0 points higher (600-1,800 steps). Budget at equal accuracy, read from
the cells without interpolation: ours at 600 steps (60.9 %) lies between the baseline at 1,200 and 1,800; at 900
(64.2 %) between the baseline at 1,800 and 2,400; at 1,200 (66.0 %) between 2,400 and 3,000; at 1,500 (67.2 %) above
the baseline at 3,000 (66.8 %); so the baseline needs more than twice the budget at each of these points. Caveat: the step of every cell was chosen on the same 16 runs on
which the accuracy is shown (best of five per method).

Commands (the shipped baseline files were written by an earlier version of `src/latent_adam.py` with the same
computation):

| Rows | Command | Output |
|---|---|---|
| baseline, step s, budget T | `python src/latent_adam.py --no-model --lr <s> --average 0.98 --decay --steps <T> --seeds 3001 3016 --marks <T>` for s in 0.02, 0.03, 0.05, 0.08, 0.12 and T in 600, 900, 1200, 1800, and s in 0.03, 0.05, 0.08 at T = 2400, 3000 | `results/latent_adam_authors_lr<s>_decay<T>{.json,_curves.pt}` |
| ours, step s, budget T | `python src/through_denoiser.py --run node_26295 --level 0.4 --lr <s> --decay --steps <T> --marks <T>` (seeds 3001-3016, the default) for s in 0.035, 0.05, 0.075, 0.11, 0.16 and T in 600, 900, 1200, 1800, and s in 0.05, 0.075, 0.11 at T = 1500 | `results/through_denoiser_node_26295_level0.4_adam<s>_decay<T>{.json,_curves.pt}` |
| constant-step lines of the figure | the accuracy at step T of the 3,000-step runs: baseline lr 0.05, averaging 0.98 (the tuning grid, `results/latent_adam_authors_lr0.05_tune_curves.pt`); ours Adam 0.05 (`python src/through_denoiser.py --run node_26295 --level 0.4 --lr 0.05`) | `results/through_denoiser_node_26295_level0.4_adam0.05_curves.pt` *(shipped; written by an earlier version of the program under the name `..._level0.4_lr0.05`)* |

### The same comparison on the reporting runs

The best cell of each method (baseline lr 0.05, ours Adam 0.075) once on the reporting runs, CIFAR-10, seeds
4001-4050. Test accuracy at the end of the run, mean and standard error over the 50 runs (for the baseline the better
of its rows with averaging 0.98 and without). Printed by `python src/protocol_tables.py`; all files *(shipped)*.

| T | baseline, lr 0.05 | ours, 300M, Adam 0.075 |
|---|---|---|
| 600 | 45.6 ± 0.7 | 60.5 ± 0.1 |
| 900 | 52.3 ± 0.6 | 63.8 ± 0.1 |
| 1,200 | 56.6 ± 0.5 | 65.8 ± 0.1 |
| 1,500 | - | 67.0 ± 0.1 |
| 1,800 | 62.0 ± 0.3 | 67.9 ± 0.1 |
| 2,400 | 64.5 ± 0.4 | - |
| 3,000 | 66.4 ± 0.3 | - |

With twice the budget the baseline still ends lower in all four pairs that can be formed without interpolation: 600
against 1,200 (60.5 and 56.6), 900 against 1,800 (63.8 and 62.0), 1,200 against 2,400 (65.8 and 64.5), 1,500 against
3,000 (67.0 and 66.4). This is a second measurement of the same gain, by the ends of complete runs with a schedule
rather than by the first crossing of a threshold. Both methods are 1-1.5 points lower here than on the exploration runs.

| Rows | Command | Output |
|---|---|---|
| baseline, budget T | `python src/latent_adam.py --no-model --lr 0.05 --average 0.98 --decay --steps <T> --seeds 4001 4050 --marks <T> --tag budget` for T in 600, 900, 1200, 1800, 2400, 3000 | `results/latent_adam_authors_lr0.05_decay<T>_budget{.json,_curves.pt}` |
| ours, budget T | `python src/through_denoiser.py --run node_26295 --level 0.4 --lr 0.075 --decay --steps <T> --marks <T> --seeds 4001 4050 --tag budget` for T in 600, 900, 1200, 1500, 1800 | `results/through_denoiser_node_26295_level0.4_adam0.075_decay<T>_budget{.json,_curves.pt}` |

## Figure "Take it apart" and section 5: the controls

### On the reporting runs (the dots of the figure)

CIFAR-10, seeds 4001-4050 (the initializations and mini-batches of the main result), 3,000 steps, noise level 0.4.
Steps to 66 % on the test images, median over the 50 runs; in brackets the 95 % interval of the median over 10,000
resamples of the runs; "share" = (baseline - row) / (baseline - full method with the 300M denoiser), the "keeps 44 %
of the gain" of the figure. Printed by `python src/protocol_tables.py`. All files *(shipped)*. The controls are
3,000-step runs; the two full-method rows are the 4,000-step runs of the main result, cut at 3,000 steps.

| Row | Steps to 66 % (runs reaching it) | Share | Command | Output `results/...` |
|---|---|---|---|---|
| tuned baseline, lr 0.05, averaging 0.98 | 2,175 [2,080; 2,250] (46 of 50) | 0 | main-result baseline command, row "0, average 0.98" | `latent_adam_authors_lr0.05_final98_curves.pt` |
| 300M, full method | 905 [880; 950] (50) | 1 | main-result command | `through_denoiser_node_26295_level0.4_adam0.075_final_curves.pt` |
| 300M, CIFAR-10 labels rolled by 3 | 940 [910; 980] (50) | 0.97 | `python src/through_denoiser.py --run node_26295 --level 0.4 --lr 0.075 --permute --seeds 4001 4050 --steps 3000 --tag final` | `..._adam0.075_permuted_final_curves.pt` |
| 300M, Jacobian frozen at the starting point | 1,610 [1,560; 1,660] (50) | 0.44 | the same with `--variant frozen` instead of `--permute` | `..._adam0.075_frozen_final_curves.pt` |
| 300M, no gradient path (the estimate is used, the step takes the raw gradient) | 1,735 [1,620; 1,840] (50) | 0.35 | `--variant straight` | `..._adam0.075_straight_final_curves.pt` |
| 300M, denoiser on step 0 only (its first guess, then the tuned baseline itself: Adam 0.05 on the sphere, averaging 0.98) | 2,030 [1,960; 2,100] (50) | 0.11 | `python src/through_denoiser.py --run node_26295 --level 0.4 --lr 0.075 --off-at 0 --off-lr 0.05 --off-warmup 100 --off-shell --average 0.98 --seeds 4001 4050 --steps 3000 --tag final` (row K = 0 of the next table) | `off_at/through_denoiser_node_26295_level0.4_adam0.075_mean0.98_off0_lr0.05_warm100_shell_final_curves.pt` |
| reference: 300M, head start only, then Adam 0.05 without the return to the sphere | 2,375 [2,290; 2,490] (47) | -0.16 | `python src/through_denoiser.py --run node_26295 --level 0.4 --lr 0.05 --variant start --seeds 4001 4050 --steps 3000 --tag final` | `..._adam0.05_start_final_curves.pt` |
| reference: the same with Adam 0.075 (the step of our method) | not reached: 24 of 50; lower end of the interval 2,710 | - | the same with `--lr 0.075` | `..._adam0.075_start_final_curves.pt` |
| 30M, full method | 1,190 [1,170; 1,230] (50) | 0.78 | main-result command with `--run base_16x64` | `through_denoiser_base_16x64_level0.4_adam0.075_final_curves.pt` |
| 30M, Jacobian frozen | 1,690 [1,600; 1,730] (50) | 0.38 | `python src/through_denoiser.py --run base_16x64 --level 0.4 --lr 0.075 --variant frozen --seeds 4001 4050 --steps 3000 --tag final` | `through_denoiser_base_16x64_level0.4_adam0.075_frozen_final_curves.pt` |
| 30M, no gradient path | 1,805 [1,730; 1,850] (50) | 0.29 | the same with `--variant straight` | `..._adam0.075_straight_final_curves.pt` |
| 30M, head start only, Adam 0.05 (the baseline's step) | 2,305 [2,210; 2,410] (50) | -0.10 | `python src/through_denoiser.py --run base_16x64 --level 0.4 --lr 0.05 --variant start --seeds 4001 4050 --steps 3000 --tag final` | `through_denoiser_base_16x64_level0.4_adam0.05_start_final_curves.pt` |

The "head start only" rows average their points with 0.99 (the default of `through_denoiser.py`), the baseline with
0.98, and run latent Adam without the return to the sphere that the tuned baseline makes for its first 1,500 steps
(without it, latent Adam needs 2,470 steps instead of 2,140 on the exploration runs); that is why they are slower than
the baseline, and why the row of the post is the one with the tuned baseline itself as the continuation. These
commands were run with this repository's `src/through_denoiser.py`; the result files are the originals.

### Figure "Take the denoiser out": the denoiser taken out after step K

Does the denoiser keep working after the first steps, or does it only give a good start? `through_denoiser.py
--off-at K`: the first K steps are the full method (300M, Adam 0.075); at step K the variable becomes the latent point
of the network estimated at that step, and from there latent Adam with empty memory goes on, without the denoiser. Two
kinds of continuation: free (no return to the sphere, step growing linearly from zero over the warm-up, read out at the
running mean 0.99 of the method) and on the sphere (`--off-shell --average 0.98`: the tuned baseline itself, put back
on the sphere up to step 1,500 and read out at its running mean 0.98). K = 0 is the denoiser on step 0 only: its first
guess, then the continuation. Check of the kind on the sphere: at noise level 0 the first guess is the starting point
itself, and that run (`--level 0 --off-at 0 --off-lr 0.05 --off-shell --average 0.98`, exploration runs) gave 1,925 /
2,060 steps to 66 % on held-out / test images against 1,915 / 2,140 for the baseline (numbers from the run log; that
result file is not shipped). A free hand-over without warm-up is not used: Adam with empty memory knocks the trained
network down on its first steps (on the exploration runs from 42.9 to 31.8 % after K = 100).

The choice, on the exploration runs (CIFAR-10, seeds 3001-3016, 3,000 steps), 97 settings: steps to 66 % on the test
images, median of the 16 runs (all 16 reach 66 % except 2,830: 11; 2,855: 12; the two cells on the sphere with step
0.075 at K = 50 and 100: 15). The free kind was tuned first, at K = 100 and 400 only (warm-up 0 / 100 / 300): warm-up
100 had the smallest sum of the two medians (1,620 + 1,295 = 2,915) and is kept for the free kind at every K. Then for
every K the chosen continuation (bold) is the one with the fewest steps among the kind on the sphere and the free kind
with warm-up 100 (at K = 0 the two settings with 2,030 are separated by the held-out images). Every chosen step is
inside its grid. A strict minimum over all rows would take warm-up 300, step 0.11 at K = 100 (1,615 against 1,620).

| Continuation | Averaging | Warm-up | Step | K = 0 | K = 50 | K = 100 | K = 200 | K = 400 | K = 800 |
|---|---|---|---|---|---|---|---|---|---|
| free | 0.99 | 0 | 0.0125 |  |  | 2,830 |  | 1,645 |  |
| free | 0.99 | 0 | 0.02 |  |  | 2,170 |  | 1,455 |  |
| free | 0.99 | 0 | 0.03 |  |  | 1,905 |  | 1,350 |  |
| free | 0.99 | 0 | 0.05 |  |  | 1,870 |  | 1,385 |  |
| free | 0.99 | 100 | 0.008 |  |  |  |  |  | 1,030 |
| free | 0.99 | 100 | 0.0125 |  |  | 2,855 |  | 1,725 | 1,030 |
| free | 0.99 | 100 | 0.02 |  |  | 2,225 |  | 1,495 | 1,020 |
| free | 0.99 | 100 | 0.03 |  |  | 1,860 |  | 1,400 | 1,065 |
| free | 0.99 | 100 | 0.05 | 2,065 | 1,855 | 1,680 | 1,475 | 1,300 | 1,180 |
| free | 0.99 | 100 | 0.075 | 2,125 | **1,770** | **1,620** | 1,445 | **1,295** | 1,255 |
| free | 0.99 | 100 | 0.11 | 2,210 | 1,805 | 1,635 | **1,410** | 1,330 | 1,370 |
| free | 0.99 | 100 | 0.16 |  |  |  | 1,450 |  |  |
| free | 0.99 | 100 | 0.24 |  |  |  | 1,630 |  |  |
| free | 0.99 | 300 | 0.05 |  |  | 1,720 |  | 1,395 |  |
| free | 0.99 | 300 | 0.075 |  |  | 1,630 |  | 1,390 |  |
| free | 0.99 | 300 | 0.11 |  |  | 1,615 |  | 1,395 |  |
| on the sphere | 0.98 | 0 | 0.003 |  |  |  |  |  | 1,010 |
| on the sphere | 0.98 | 0 | 0.005 |  |  |  |  |  | 980 |
| on the sphere | 0.98 | 0 | 0.008 |  |  |  |  |  | **940** |
| on the sphere | 0.98 | 0 | 0.0125 |  |  |  | 2,295 | 1,630 | 965 |
| on the sphere | 0.98 | 0 | 0.02 |  |  |  | 1,750 | 1,435 | 1,030 |
| on the sphere | 0.98 | 0 | 0.03 | 2,210 | 1,955 | 1,760 | 1,590 | 1,340 | 1,130 |
| on the sphere | 0.98 | 0 | 0.05 | 2,030 | 1,855 | 1,725 | 1,695 | 1,565 | 1,435 |
| on the sphere | 0.98 | 0 | 0.075 | 2,395 | 2,340 | 2,245 | 2,040 | 2,020 | 2,030 |
| on the sphere | 0.98 | 100 | 0.0125 |  |  |  | 2,305 | 1,695 | 985 |
| on the sphere | 0.98 | 100 | 0.02 |  |  |  | 1,845 | 1,395 | 1,040 |
| on the sphere | 0.98 | 100 | 0.03 | 2,170 | 1,990 | 1,770 | 1,645 | 1,375 | 1,060 |
| on the sphere | 0.98 | 100 | 0.05 | **2,030** | 1,795 | 1,705 | 1,615 | 1,550 | 1,265 |
| on the sphere | 0.98 | 100 | 0.075 | 2,135 | 2,010 | 1,840 | 1,745 | 1,735 | 1,700 |
| on the sphere | 0.99 | 100 | 0.03 |  |  |  |  |  | 1,055 |
| on the sphere | 0.99 | 100 | 0.05 |  |  | 1,725 |  |  |  |

Near the start the kind on the sphere is the better continuation (K = 0: 2,030 against 2,065), from a trained point
the free one (K = 50 to 400); at K = 800 the best is a very small step on the sphere (940; the best free one 1,020).

The result, one run per K on the reporting runs (CIFAR-10, seeds 4001-4050, 3,000 steps). Median test accuracy over the
runs at steps 300 / 1,000 / 2,000; steps to 66 % on the test images, median [95 % interval of the median] (runs
reaching it); "later" = runs that reach 66 % later than the same run of the full method; "kept" = share of the gain
kept, (baseline - row) / (baseline - full method):

| Row | Continuation | Accuracy at 300 / 1,000 / 2,000, % | Steps to 66 % | Later | Kept |
|---|---|---|---|---|---|
| denoiser on step 0 only | on the sphere, step 0.05, warm-up 100 | 47.3 / 59.6 / 65.8 | 2,030 [1,960; 2,100] (50) | 50 of 50 | 11 % |
| taken out after step 50 | free, step 0.075, warm-up 100 | 50.4 / 61.6 / 66.6 | 1,790 [1,730; 1,890] (50) | 50 of 50 | 30 % |
| taken out after step 100 | free, step 0.075, warm-up 100 | 52.1 / 62.6 / 66.8 | 1,690 [1,570; 1,770] (50) | 50 of 50 | 38 % |
| taken out after step 200 | free, step 0.11, warm-up 100 | 54.7 / 63.2 / 67.5 | 1,500 [1,430; 1,540] (50) | 50 of 50 | 53 % |
| taken out after step 400 | free, step 0.075, warm-up 100 | 56.4 / 64.0 / 68.0 | 1,315 [1,290; 1,360] (50) | 50 of 50 | 68 % |
| taken out after step 800 | on the sphere, step 0.008, no warm-up | 57.6 / 66.3 / 67.8 | 920 [880; 960] (50) | 30 of 50 | 99 % |
| not taken out (full method) | | 56.4 / 66.5 / 69.8 | 905 [880; 950] (50) | - | 100 % |
| tuned baseline, lr 0.05, averaging 0.98 | | 39.6 / 58.0 / 65.2 | 2,175 [2,080; 2,250] (46) | 50 of 50 | 0 |

The longer the denoiser stays in the loop, the earlier the target. Taken out after step 400 the run needs 1,315 steps
against 905, after step 100 1,690: these rows, whose intervals do not overlap that of the full method, are what shows
that the denoiser works beyond the starting point. Taken out after step 800 the run barely falls behind (920 against
905, the intervals overlap): by step 800 the network is close to the target, and steps to 66 % hardly separate these
two rows. The denoiser on step 0 only, followed by the tuned baseline itself, keeps 11 % of the gain (2,030 against
2,175). For K = 200 the setting chosen earlier for all K (step 0.075) gave 1,455 on the same reporting runs; by the
rule the chosen 1,500 is the row, the difference is within the spread. Printed by `python src/protocol_tables.py`;
all files *(shipped)*; the two superseded rows (K = 200 and 800 with the earlier free setting, 1,455 and 1,240) are
kept in `results/off_at_superseded/` and read by no program. Commands: `docs/REPRODUCE.md`, section 4.5.

### Pretrained start (data table of the figure, appendix B)

`python src/pretrained_finetune.py` -> `results/pretrained_finetune.json` *(shipped)*. 16 networks trained with the
zoo's recipe on tasks from CIFAR-100 classes 0-79 (median accuracy 61.8 % on their own tasks), then trained on
CIFAR-10, seeds 3001-3016, 4,000 steps; new random last layer (`ft`) or first a linear classifier on the frozen
features (`lpft`, not counted in the steps). Steps to 66 % on test images, median (runs reaching it of 16):

| Start | Adam on the weights, lr 0.01, averaging 0.99 | latent Adam (the baseline), averaging 0.98: lr 0.03 | 0.05 | 0.08 |
|---|---|---|---|---|
| new last layer (`ft`) | 2,315 (13) | 2,865 (14) | 2,775 (16) | 2,965 (16) |
| last layer fitted first (`lpft`) | 2,770 (13) | 2,680 (16) | 2,630 (16) | 3,140 (15) |

The other 14 Adam-on-weights cells (lr 0.003 / 0.02 / 0.03, and no averaging) have medians later than these or
reach 66 % in fewer than half of the runs; all 22 cells are printed by `src/protocol_tables.py`. The best cell in
which all 16 runs reach 66 % is 2,630 steps (latent Adam, `lpft`, lr 0.05; inside its grid). For comparison on the
same seeds: the baseline from a random start 2,140, our method 915 (rows below). The pretrained start leads early:
after 300 steps 52.6 % (latent Adam, `lpft`, lr 0.03) and 53.3 % (Adam on the weights, `lpft`, 0.01, averaging 0.99)
against 40.1 % for the baseline from a random start (`results/latent_adam_authors_lr0.05_tune_curves.pt`, row
"0, average 0.98", step 300).

### On the exploration runs (the rest of the data table)

CIFAR-10, seeds 3001-3016 (the default of the programs), noise level 0.4, Adam step 0.075 unless stated.

| Button / reference | Value (held-out / test) | Command | Output |
|---|---|---|---|
| reference "full method, 300M" | 855 / 915 | `python src/through_denoiser.py --run node_26295 --lr 0.075` *(rebuilt)* | `results/through_denoiser_node_26295_level0.4_adam0.075.json` |
| Shuffle the labels | 850 / 895 | `... --run node_26295 --lr 0.075 --permute` *(rebuilt)* | `..._permuted.json` |
| Keep only the head start | 2,455 / 2,530 | `... --run node_26295 --lr 0.075 --variant start` *(rebuilt)* | `..._start.json` |
| head start with the baseline's step (30M) | 2,090 / 2,220 | `... --run base_16x64 --lr 0.05 --variant start` *(rebuilt)* | |
| Cut the gradient path | 1,460 / 1,640 | `... --run node_26295 --lr 0.075 --variant straight` *(rebuilt)* | `..._straight.json` |
| Freeze the Jacobian (30M) | 1,440 / 1,670; without Jacobian 1,560 / 1,735 | `... --run base_16x64 --lr 0.075 --variant frozen` and `--variant straight` *(rebuilt)* | |
| reference "full method, 30M" | 1,075 / 1,170 | `... --run base_16x64 --lr 0.075` *(rebuilt)* | |
| reference "30M, level 0.2" | 1,550 / 1,665 | `... --run base_16x64 --level 0.2 --lr 0.05` | |
| Drop the denoiser, keep the step rule | 2,715 / 3,085 | `python src/step_rule_without_denoiser.py --run node_26295 --rule chunks --multiplier <m>` for m in 0.09, 0.125, 0.18, 0.25, 0.36, 0.5 (lengths 0.0045-0.025; 4,000 steps) | `results/step_rule_without_denoiser_node_26295_chunks<m>.json` |
| reference "fixed-length step through the 300M denoiser" | 920 / 950 | `python src/through_denoiser.py --run node_26295 --rule chunks` (length 0.0125, the default) | `..._chunks0.0125.json` |
| Swap in a linear filter | not reached (1 / 0 of 16); 26.8 / 38.7 / 54.8 / 61.4 / 64.3 % | `python src/linear_filter.py --zoo zoo/train --networks 8192 --level 0.2`, with `zoo/train` the zoo of the 300M model (70,651 networks; the 4,095-network zoo of the 30M model is too small); m, d of `base_16x64` | `results/linear_filter_8192_level0.2.json` |
| Give Adam a pretrained network | 2,055 / 2,380 (14 / 12 of 16) | `python src/pretrained_finetune.py`, row "ft 0.01 0.99". The program is not deterministic (bfloat16, cuDNN autotuning): a second run gave 2,055 / 2,455 (14 / 13), the shipped third run (the one with the latent rows) 2,040 / 2,315 (14 / 13) | `results/pretrained_finetune.json` *(shipped: the third run)* |
| reference "tuned baseline" | 1,915 / 2,140 | the tuning grid above, lr 0.05, row "0, average 0.98" | |
| Cheat: four batches per step | 460 / 475 | `python src/through_denoiser.py --run node_26295 --lr 0.075 --batch-times 4` *(rebuilt)* | `..._batches4.json` |

## Section 6: what a step costs

| Post | Value | Command / source | Output |
|---|---|---|---|
| Section 6 | one network: 11 ms (latent optimization), 42 ms (300M), 26 ms (30M); 50 networks: 16, 54, 27 ms | `python src/step_time.py --nets 1 50 --runs base_16x64 node_26295` (measured on an idle H100: 10.7 / 42.1 / 26.0 and 15.6 / 53.9 / 27.0 ms) | printed only |
| Section 6 | "a step is 3.9x more expensive" | 42.1 / 10.7 (one network); with 50 networks it is 53.9 / 15.6 = 3.5x | — |
| Section 6, appendix B | 300M: 26,295 training steps, 5.0 hours, 330 million parameters, 256 networks per GPU, two batches per update | fields `step`, `hours`, `args` of the 300M checkpoint (printed by `step_time.py`) | — |
| Section 6, appendix B | 4 GPUs, about 20 GPU-hours (5.0 h x 4) | not stored in the checkpoint (see "Not reproducible from this repository") | — |
| Section 6 | the zoo launch generated 65,536 networks by default, about 3,400 networks per GPU-hour | the zoo of the 300M model: the 2 files of 2,048 networks of the 30M zoo plus 130 files of 512 networks (128 x 512 = 65,536 was the launch setting; 130 files were written), 70,651 networks after 5 were dropped at chance level; throughput measured with `src/make_zoo.py`: 3,000-3,400 networks per GPU-hour on an H100 | — |
| Appendix B | 30M: 35 million parameters (width 512, 10 blocks), 13,100 steps, 6.7 hours | fields of the 30M checkpoint; training commands in `docs/REPRODUCE.md` | — |

## Appendix B: setup and the large-model table

| Post | Value | Source |
|---|---|---|
| CNN | 14,666 weights, 126 chunks of 128 numbers, convolutions with 16 / 32 / 32 channels | `src/tasks.py` (`SmallCNN`), `src/latent.py` |
| CIFAR-10 split | 45,834 training images, 4,166 held out, 10,000 test | `src/tasks.py` (`benchmark_cifar10`, `benchmark_cifar10_val`) |
| SVHN | 73,257 training images (last twelfth held out), 26,032 test, own channel statistics | `src/prepare_svhn.py`, `src/benchmark.py` (`load_svhn`) |
| Zoo | latent optimization, 4,000 steps, lr 0.03, cosine decay over the last quarter, classes 0-79, near-duplicates excluded, chance-level networks dropped | `src/make_zoo.py`, `src/near_duplicates.py`, `results/cifar100_near_duplicates_of_cifar10.pt` *(shipped)* |
| Large-model table | losses and gradient cosines for three Hugging Face models | `python src/population_probe.py --refine` *(rebuilt)* -> `results/population_probe_refine.json` *(shipped)*; the "uniform guess" column is ln(number of classes or vocabulary size) |

## Final protocol on fresh seeds (figure "Move the finish line", "fresh" runs)

The checkpoints, step rules, settings and thresholds were fixed before these runs, and the seeds were not used before:
CIFAR-10 7001-7050, held-out CIFAR-100 classes 8001-8032, SVHN 9001-9032 (the SVHN runs are those of the main
result). 3,000 steps per run. Cells: median steps to the threshold on test images (runs reaching it); ratio = baseline
median / our median, in brackets the 95 % bootstrap interval (`benchmark.ratio_interval`: the same runs resampled for
both methods, 10,000 resamples). The baseline is Theta's latent optimization with lr 0.05 (on SVHN lr 0.02, tuned on
SVHN), run with averaging 0.98 and 0.99; by the rule written down before the runs, at every threshold the better of
the two rows (fewer median steps) goes into the ratio. The better row is 0.98 everywhere except CIFAR-10 at 66 %,
where it is 0.99 (2,200 against 2,220 steps). Printed by `python src/protocol_tables.py`.

| Task, threshold | Baseline 0.98 / 0.99 | 300M, Adam 0.075 | 300M, chunks 0.018 | fine-tuned 300M, Adam 0.075 | fine-tuned 300M, chunks 0.018 | 30M, Adam 0.075 | 30M, chunks 0.018 |
|---|---|---|---|---|---|---|---|
| CIFAR-10, 50 % | **550** (50) / 600 (50) | 175 (50); 3.14 [2.94; 3.29] | 175; 3.14 [2.94; 3.29] | 120; 4.58 [4.08; 4.67] | 130; 4.23 [4.08; 4.38] | 240; 2.29 [2.12; 2.33] | 240; 2.29 [2.16; 2.33] |
| CIFAR-10, 55 % | **770** (50) / 820 (50) | 270 (50); 2.85 [2.75; 3.04] | 270; 2.85 [2.81; 3.04] | 225; 3.42 [3.30; 3.59] | 230; 3.35 [3.17; 3.50] | 355; 2.17 [2.11; 2.26] | 380; 2.03 [2.00; 2.14] |
| CIFAR-10, 60 % | **1,195** (50) / 1,240 (50) | 430 (50); 2.78 [2.66; 2.95] | 420; 2.85 [2.74; 3.02] | 390; 3.06 [2.92; 3.26] | 390; 3.06 [2.92; 3.26] | 565; 2.12 [2.05; 2.27] | 630; 1.90 [1.84; 2.05] |
| CIFAR-10, 63 % | **1,680** (50) / 1,705 (50) | 610 (50); 2.75 [2.68; 2.90] | 600; 2.80 [2.68; 2.93] | 550; 3.05 [2.95; 3.16] | 540; 3.11 [3.00; 3.23] | 780; 2.15 [2.08; 2.25] | 870; 1.93 [1.82; 1.99] |
| CIFAR-10, **66 %** | 2,220 (49) / **2,200** (49) | **905 (50); 2.43 [2.32; 2.55]** | 930; 2.37 [2.25; 2.52] | 830; 2.65 [2.56; 2.77] | 790; 2.78 [2.63; 2.91] | 1,155; 1.90 [1.81; 1.99] | 1,395; 1.58 [1.52; 1.68] |
| CIFAR-10, 67 % | **2,515** (45) / 2,520 (44) | 1,080 (50); 2.33 [2.21; 2.46] | 1,090; 2.31 [2.18; 2.42] | 980; 2.57 [2.43; 2.70] | 940; 2.68 [2.54; 2.81] | 1,345; 1.87 [1.72; 1.96] | 1,650; 1.52 [1.46; 1.59] |
| CIFAR-10, 68 % | **2,880** (32) / 2,900 (34) | 1,295 (50); 2.22 [2.12; 2.33] | 1,320; 2.18 [2.08; 2.30] | 1,190; 2.42 [2.34; 2.58] | 1,130; 2.55 [2.44; 2.71] | 1,705; 1.69 [1.61; 1.85] | 2,000; 1.44 [1.40; 1.50] |
| held-out classes, 50 % | **260** (32) / 305 (32) | 85 (32); 3.06 [2.36; 4.33] | 80; 3.25 [2.86; 4.17] | 35; 7.43 [4.33; 8.67] | 50; 5.20 [4.00; 6.50] | 125; 2.08 [1.73; 2.89] | 105; 2.48 [1.93; 3.00] |
| held-out classes, 55 % | **325** (32) / 380 (32) | 105 (32); 3.10 [2.75; 3.81] | 100; 3.25 [2.60; 3.64] | 60; 5.42 [3.81; 7.75] | 65; 5.00 [3.26; 5.67] | 155; 2.10 [1.78; 2.43] | 150; 2.17 [1.88; 2.50] |
| held-out classes, **60 %** | **425** (32) / 470 (32) | **145 (32); 2.93 [2.62; 4.12]** | 140; 3.04 [2.77; 3.64] | 85; 5.00 [3.37; 5.86] | 100; 4.25 [2.88; 5.12] | 210; 2.02 [1.86; 2.59] | 195; 2.18 [1.79; 2.53] |
| held-out classes, 63 % | **485** (28) / 550 (29) | 165 (31); 2.94 [2.51; 3.62] | 165 (30); 2.94 [2.51; 3.55] | 115 (29); 4.22 [2.92; 4.89] | 130 (31); 3.73 [2.70; 4.45] | 240 (26); 2.02 [1.87; 2.26] | 235 (27); 2.06 [1.54; 2.30] |
| SVHN, 64 % | **915** (32) / 965 (32) | 425 (32); 2.15 [1.95; 2.45] | 505; 1.81 [1.31; 2.29] | 250; 3.66 [3.44; 3.96] | 250; 3.66 [3.31; 3.96] | 455; 2.01 [1.83; 2.26] | 475; 1.93 [1.60; 2.15] |
| SVHN, **66 %** | **965** (32) / 1,005 (32) | **450 (32); 2.14 [1.98; 2.43]** | 535; 1.80 [1.33; 2.24] | 270; 3.57 [3.29; 3.92] | 280; 3.45 [3.18; 3.74] | 475; 2.03 [1.84; 2.24] | 500; 1.93 [1.62; 2.12] |
| SVHN, 83 % | **2,555** (28) / 2,575 (27) | 1,195 (32); 2.14 [2.03; 2.44] | 1,640 (26); 1.56 [1.17; 1.88] | 830 (32); 3.08 [2.94; 3.32] | 790 (32); 3.23 [3.06; 3.51] | 1,345 (32); 1.90 [1.83; 2.06] | 1,585 (29); 1.61 [1.38; 1.74] |

The bold baseline cell is the row that goes into the ratios. Where the reached count is omitted, all runs reach the
threshold. The CIFAR-10 thresholds 50-68 % and the held-out thresholds 50-63 % are the ones written down before the
runs; the SVHN thresholds are the accuracy of the baseline after 300, 1,000 and 3,000 steps rounded down (20, 64,
83 %), with 66 % as on CIFAR-10; 20 % is the share of the most frequent digit, says nothing, and is left out here
(`src/protocol_tables.py` prints it). The post applies the two-row rule to CIFAR-10 and the held-out classes; on SVHN
the row 0.98 is the better one at every threshold anyway.

**The fine-tuned 300M checkpoint (`ft_early_300`)** was measured in the same protocol. It is one of three fine-tuning
runs of the 300M denoiser (`src/finetune_on_states.py`), chosen on the CIFAR-10 exploration runs (seeds 3001-3016:
765 / 830 steps to 66 % against 855 / 915 for the original). The other two were worse than the original on the same
runs: a repeat with another random seed of the fine-tuning, 1,005 / 1,230 (training step 37,711, 11,416 fine-tuning
steps), and a second stage on top of the first, 1,095 on test images (both better on held-out CIFAR-100 tasks, seeds
5001-5032: 170 and 155 steps against 245). So the gain of `ft_early_300` is a property of one selected checkpoint,
not of the fine-tuning procedure. The checkpoint is not among the files listed for publication; how to make one is in
`docs/REPRODUCE.md`, section 4.9.

Commands (exact, from the run script):

| Rows | Command | Output |
|---|---|---|
| baseline, CIFAR-10 | `python src/latent_adam.py --no-model --lr 0.05 --average 0.98 0.99 --steps 3000 --seeds 7001 7050 --tag final7`, rows "0, average 0.98" and "0, average 0.99" | `results/latent_adam_authors_lr0.05_final7{.json,_curves.pt}` *(shipped)* |
| baseline, held-out classes | `python src/latent_adam.py --no-model --lr 0.05 --average 0.98 0.99 --steps 3000 --heldout --seeds 8001 8032 --tag final8` | `results/latent_adam_authors_heldout_lr0.05_final8{.json,_curves.pt}` *(shipped)* |
| ours, CIFAR-10 | `python src/through_denoiser.py --run <node_26295, ft_early_300 or base_16x64> --level 0.4 --lr 0.075 --steps 3000 --seeds 7001 7050 --tag final7`, and the same with `--rule chunks --lr 0.018` | `results/through_denoiser_<run>_level0.4_<adam0.075 or chunks0.018>_final7{.json,_curves.pt}` *(shipped)* |
| ours, held-out classes | `python src/through_denoiser.py --run <run> --level 0.4 --lr 0.075 --steps 3000 --heldout --seeds 8001 8032 --tag final8`, and the same with `--rule chunks --lr 0.018` | `..._heldout_final8{.json,_curves.pt}` *(shipped)* |
| SVHN, all rows | the SVHN commands of the main result above (for `ft_early_300` with `--run ft_early_300`) | `..._svhn_final{.json,_curves.pt}` *(shipped)* |

## Four more tasks outside CIFAR, our method not tuned

MNIST, Fashion-MNIST, KMNIST and EuroSAT, seen neither by the zoo nor by the denoiser (`--other`, preparation and
order in `docs/REPRODUCE.md`, section 4.10). The baseline was tuned on every task (seeds 3001-3016; chosen: MNIST lr
0.02, the other three lr 0.03, all with averaging 0.98, every best step inside the grid); our method was not tuned in
anything (level 0.4, Adam 0.075 or the fixed-length step 0.018, the three checkpoints). Comparison on seeds
9001-9032, 3,000 steps, every row once. The thresholds are the baseline's mean test accuracy after 300, 1,000 and
3,000 steps rounded down, fixed from the baseline's curves before ours were looked at; the middle one is the main
threshold. At every threshold the better of the two baseline rows (averaging 0.98 or none; none is faster at the lower
thresholds) goes into the ratio. Cells: median steps to the main threshold on test images, ours / baseline (runs
reaching it, if not all 32); ratio = baseline median / our median with the 95 % bootstrap interval
(`benchmark.ratio_interval`); "earlier" = runs (of 32) that reach the main threshold before the same run of the
baseline; ratios at the lower and upper thresholds; our test accuracy after 300 / 1,000 / 3,000 steps (the baseline's
in the first column). Printed by `python src/protocol_tables.py`; all files *(shipped)*.

| Task (thresholds, main in bold); baseline step; its accuracy at 300 / 1,000 / 3,000 | Row | Steps, ours / baseline | Ratio [95 %] | Earlier | Ratio, lower / upper threshold | Accuracy at 300 / 1,000 / 3,000, % |
|---|---|---|---|---|---|---|
| EuroSAT (74 / **83** / 91 %); baseline lr 0.03; 74.6 / 83.8 / 91.5 | 300M, Adam 0.075 | 260 / 890 | 3.42 [3.26; 3.68] | 32 | 2.64 / 3.20 | 84.4 / 91.6 / 93.6 |
|  | 300M, chunks 0.018 | 245 / 890 | 3.63 [3.38; 3.88] | 32 | 2.64 / 3.64 | 85.0 / 92.0 / 93.8 |
|  | fine-tuned 300M, Adam 0.075 | 230 / 890 | 3.87 [3.74; 4.23] | 32 | 4.14 / 3.64 | 85.4 / 92.1 / 93.7 |
|  | fine-tuned 300M, chunks 0.018 | 225 / 890 | 3.96 [3.74; 4.23] | 32 | 3.62 / 3.93 | 85.5 / 92.3 / 93.9 |
|  | 30M, Adam 0.075 | 370 / 890 | 2.41 [2.32; 2.56] | 32 | 1.81 / 2.29 | 81.2 / 90.1 / 93.3 |
|  | 30M, chunks 0.018 | 390 / 890 | 2.28 [2.17; 2.45] | 32 | 1.81 / 2.19 | 80.6 / 89.9 / 93.2 |
| KMNIST (58 / **83** / 89 %); baseline lr 0.03; 58.7 / 83.4 / 89.7 | 300M, Adam 0.075 | 485 / 935 | 1.93 [1.83; 2.07] | 31 | 2.18 / 1.85 | 73.6 / 87.1 / 91.1 |
|  | 300M, chunks 0.018 | 425 / 935 | 2.20 [2.07; 2.33] | 32 | 2.18 / 2.12 | 77.8 / 88.5 / 91.6 |
|  | fine-tuned 300M, Adam 0.075 | 480 / 935 | 1.95 [1.88; 2.11] | 32 | 3.00 / 1.80 | 78.4 / 88.0 / 91.3 |
|  | fine-tuned 300M, chunks 0.018 | 410 / 935 | 2.28 [2.19; 2.41] | 32 | 3.00 / 2.21 | 79.6 / 88.8 / 91.7 |
|  | 30M, Adam 0.075 | 510 / 935 | 1.83 [1.73; 1.96] | 32 | 2.00 / 1.59 | 75.6 / 87.3 / 91.1 |
|  | 30M, chunks 0.018 | 505 / 935 | 1.85 [1.74; 1.98] | 32 | 2.00 / 1.68 | 76.4 / 87.4 / 91.2 |
| Fashion-MNIST (78 / **85** / 89 %); baseline lr 0.03; 78.5 / 85.8 / 89.2 | 300M, Adam 0.075 | 350 / 825 | 2.36 [2.25; 2.45] | 32 | 2.43 / 2.08 | 84.3 / 88.5 / 90.2 |
|  | 300M, chunks 0.018 | 330 / 825 | 2.50 [2.41; 2.62] | 32 | 2.33 / 2.24 | 84.6 / 88.7 / 90.2 |
|  | fine-tuned 300M, Adam 0.075 | 330 / 825 | 2.50 [2.30; 2.59] | 32 | 3.11 / 2.07 | 84.5 / 88.6 / 90.2 |
|  | fine-tuned 300M, chunks 0.018 | 320 / 825 | 2.58 [2.47; 2.74] | 32 | 2.80 / 2.40 | 84.8 / 88.8 / 90.3 |
|  | 30M, Adam 0.075 | 390 / 825 | 2.12 [1.93; 2.24] | 32 | 2.00 / 1.89 | 83.5 / 88.3 / 90.1 |
|  | 30M, chunks 0.018 | 420 / 825 | 1.96 [1.88; 2.18] | 32 | 1.87 / 1.79 | 83.1 / 88.1 / 90.0 |
| MNIST (93 / **97** / 98 %); baseline lr 0.02; 93.5 / 97.5 / 98.6 | 300M, Adam 0.075 | 300 / 690 | 2.30 [2.20; 2.41] | 32 | 2.25 / 2.58 | 96.0 / 98.5 / 98.9 |
|  | 300M, chunks 0.018 | 250 / 690 | 2.76 [2.58; 2.88] | 32 | 2.25 / 3.36 | 97.4 / 98.7 / 99.0 |
|  | fine-tuned 300M, Adam 0.075 | 270 / 690 | 2.56 [2.44; 2.68] | 32 | 2.70 / 2.74 | 97.3 / 98.5 / 99.0 |
|  | fine-tuned 300M, chunks 0.018 | 240 / 690 | 2.88 [2.75; 2.92] | 32 | 2.70 / 3.40 | 97.5 / 98.7 / 99.0 |
|  | 30M, Adam 0.075 | 300 / 690 | 2.30 [2.13; 2.43] | 32 | 2.08 / 2.49 | 96.1 / 98.5 / 98.9 |
|  | 30M, chunks 0.018 | 300 / 690 | 2.30 [2.16; 2.41] | 32 | 1.93 / 2.85 | 97.0 / 98.6 / 99.0 |

On all four tasks, in all 24 rows and at all three thresholds our median is below the baseline's. For the 300M
denoiser with Adam at the main threshold the ratio is 1.93 (KMNIST) to 3.42 (EuroSAT). At 3,000 steps our accuracy is
above the baseline's on all four tasks (300M, Adam: 93.6 against 91.5, 91.1 against 89.7, 90.2 against 89.2, 98.9
against 98.6).

| Rows | Command | Output `results/...` |
|---|---|---|
| baseline | `python src/latent_adam.py --no-model --other <task> --lr <0.02 for mnist, else 0.03> --average 0.98 --seeds 9001 9032 --steps 3000 --marks 100 300 1000 2000 3000 --tag final` | `latent_adam_authors_<task>_lr<s>_final_curves.pt` |
| ours | `python src/through_denoiser.py --run <node_26295, ft_early_300 or base_16x64> --other <task> --level 0.4 --lr 0.075 --seeds 9001 9032 --tag final`, and the same with `--rule chunks --lr 0.018` | `through_denoiser_<run>_level0.4_<adam0.075 or chunks0.018>_<task>_final_curves.pt` |

## What did not work: transfer to other architectures

### GPT-2 64x3 on character-level text

The 300M denoiser, trained only on SmallCNN networks, put without retraining into the optimization of a GPT-2-like
network of width 64 and 3 layers (191,040 weights, 2,010 Theta chunks, one Theta window) on character-level
tinyshakespeare (65 characters; the last tenth held out). Loss on 2,048 held-out windows, nats per character, mean over
8 runs (seeds 3001-3008), 3,000 steps; the best step of each method was chosen on 2 runs of 1,500 steps (grids:
weights 0.0003-0.01, latent 0.01-0.1, through 0.01-0.4).

| Method, step | 100 | 300 | 1,000 | 2,000 | 3,000 | Command | Output |
|---|---|---|---|---|---|---|---|
| Adam on the weights, 0.001 | 2.743 | 2.330 | 1.834 | 1.670 | 1.623 | `python src/transfer_probe.py --text data/tinyshakespeare.txt --method weights --lr 0.001 --steps 3000 --seeds 3001 3008` | `results/transfer_probe_gpt64x3_weights0.001_mean0.pt` *(shipped)* |
| latent optimization (averaging 0.98), 0.03 | 2.647 | 2.325 | 1.736 | 1.635 | 1.608 | `python src/transfer_probe.py --text data/tinyshakespeare.txt --method latent --lr 0.03 --steps 3000 --seeds 3001 3008` | `results/transfer_probe_gpt64x3_latent0.03_mean0.98.pt` *(shipped)* |
| through the denoiser (start subtracted), 0.1 | 2.618 | 2.432 | 1.783 | 1.637 | 1.606 | `python src/transfer_probe.py --text data/tinyshakespeare.txt --method through --run node_26295 --lr 0.1 --steps 3000 --seeds 3001 3008` | `results/transfer_probe_gpt64x3_through0.1_mean0.99_node_26295_level0.4_start.pt` *(shipped)* |

Paired differences (same seed, ± standard error over 8 runs):

| Step | through - latent | through - weights | latent - weights |
|---|---|---|---|
| 100 | -0.029 ± 0.028 | -0.125 ± 0.026 | -0.096 ± 0.009 |
| 300 | +0.107 ± 0.020 | +0.102 ± 0.010 | -0.005 ± 0.017 |
| 1,000 | +0.047 ± 0.031 | -0.050 ± 0.026 | -0.098 ± 0.015 |
| 2,000 | +0.002 ± 0.012 | -0.033 ± 0.010 | -0.035 ± 0.009 |
| 3,000 | -0.002 ± 0.010 | -0.017 ± 0.008 | -0.015 ± 0.007 |

Without a zoo of this architecture the denoiser gives no gain over latent optimization at the end of the run and is
worse in the middle. In the shipped files the field `args["text"]` was set to `data/tinyshakespeare.txt`; the runs read
the same file from another folder.

### ViT-Tiny on CIFAR-10

`src/transfer_probe.py --net vit`: a ViT of width 192, 12 layers, 3 heads, with the tensor names and shapes of the timm
library (5,550,952 weights). Theta has no text embeddings for a position table of 65 places or an output layer of 10
labels, so the input is the central 28x28 crop of a CIFAR-10 image (49 patches of 4x4 plus the class token,
position table [1, 50, 192]) and the output layer has 1,000 rows of which the first 10 are used. CIFAR-10 split as in
the benchmark (the last twelfth of the training images unused), batch 128 per network, measure on the 10,000 test
images. The network is cut into 28,672 chunks, 14 Theta windows of 2,048 chunks; Theta's autoencoder and the denoiser
see every window separately (the denoiser was trained on 126 chunks). As for GPT-2: m = 0, d the median spread of the
SmallCNN zoo, the first estimate subtracted, level 0.4, the 300M denoiser. The step grid on seeds 3001-3002, 1,000
steps; mean of the 2 runs; the two runs of a cell differ by up to 2.2 points at step 1,000.

| Method | Step | Loss, step 300 | Loss, step 1,000 | Accuracy, step 300, % | Accuracy, step 1,000, % |
|---|---|---|---|---|---|
| Adam on the weights | 0.00003 | 1.745 | 1.505 | 35.0 | 45.6 |
| Adam on the weights | 0.0001 | 1.671 | 1.289 | 37.1 | 53.8 |
| Adam on the weights | **0.0003** | 1.665 | 1.282 | 37.5 | **53.9** |
| Adam on the weights | 0.001 | 1.732 | 1.426 | 34.1 | 47.3 |
| Adam on the weights | 0.003 | 2.065 | 2.024 | 20.0 | 22.5 |
| latent optimization (averaging 0.98) | 0.003 | 1.638 | 1.204 | 39.2 | 56.4 |
| latent optimization | **0.01** | 1.531 | 1.090 | 44.5 | **60.8** |
| latent optimization | 0.03 | 1.498 | 1.104 | 45.5 | 60.7 |
| latent optimization | 0.1 | 1.541 | 1.223 | 44.2 | 55.9 |
| through the denoiser (averaging 0.99) | 0.01 | 1.643 | 1.161 | 39.4 | 58.3 |
| through the denoiser | **0.03** | 1.583 | 1.082 | 42.1 | **61.0** |
| through the denoiser | 0.1 | 1.567 | 1.095 | 43.0 | 60.9 |
| through the denoiser | 0.3 | 1.647 | 1.156 | 39.3 | 58.2 |

Commands: `python src/transfer_probe.py --net vit --method <weights, latent or through> --lr <step> --steps 1000
--seeds 3001 3002 --marks 100 300 600 1000` (`through` uses `--run node_26295`, the default; the averaging 0 / 0.98 /
0.99 for weights / latent / through is the program's default per method). Output: `results/transfer_probe_vit192x12_<method><step>_mean<b>[...].pt`;
the 13 files of seeds 3001-3002 are shipped in `results/transfer_vit/seeds_3001_3002/` (moved there so that a run on
other seeds, which writes the same names, does not overwrite them). Numbers: mean over the runs of the fields
`curve` (loss) and `accuracy` (a fraction) at the checks 300 and 1,000.

The best step of every method is inside its grid. The best cells were repeated on seeds 3003-3004 (same commands
with `--seeds 3003 3004` and the three steps 0.0003 / 0.01 / 0.03; files in `results/transfer_vit/seeds_3003_3004/`).
Over the four runs, test accuracy at step 1,000, mean and standard error (printed by `python src/protocol_tables.py`):

| Method | Step | Accuracy, step 300, % | Accuracy, step 1,000, % | The four runs at step 1,000 |
|---|---|---|---|---|
| Adam on the weights | 0.0003 | 37.8 | 54.2 ± 0.3 | 53.3 / 54.5 / 54.8 / 54.3 |
| latent optimization | 0.01 | 44.3 | 61.1 ± 0.3 | 60.3 / 61.3 / 61.3 / 61.4 |
| through the denoiser | 0.03 | 42.6 | 61.3 ± 0.2 | 61.0 / 61.1 / 61.7 / 61.5 |

Paired difference "through the denoiser - latent optimization" at step 1,000: +0.27 ± 0.17 points, within two
standard errors: level. There is no speed-up on this task. The denoiser, trained on a zoo of SmallCNNs, does not
break the optimization of a network 380 times larger of another architecture (its 14 windows handled separately),
but without a zoo of this architecture it does not speed it up; in the middle of the run latent optimization leads
(at step 300 by 1.7 points over the four runs), as with GPT-2. Both latent methods are
well above Adam on the weights, but that Adam has a constant step without warm-up or decay, a weak setting for a ViT,
so the 7 points do not mean that Theta's latent space speeds up a ViT.

## Not reproducible from this repository, or without a recorded source

- **4 GPUs.** The number of GPUs of the 300M training run is not stored in its checkpoint; it is known from the launch
  description only. "About 20 GPU-hours" is 5.0 hours times 4.
- **The exact code of the 300M training run.** The checkpoint's settings contain options (`accumulate: 2`,
  `grow_zoo`, `expand_at_shards`) that `src/train_node.py` does not have: the run used a modified copy that is not
  available. Training from scratch with `src/train_node.py` gives a model of the same architecture and objective but
  without gradient accumulation and with a denoiser that also receives the gradient point (see `docs/REPRODUCE.md`).
  How many zoo networks existed at step 26,295 was not recorded.
- **The exact zoo of the 300M model.** The zoo it read had 70,651 networks in 132 files, all from the training classes:
  the 2 files of 2,048 networks of the 30M zoo and 130 files of 512 networks. The settings stored in the files are
  the defaults of `src/make_zoo.py` (4,000 steps, lr 0.03, 1,500 sphere steps, batch 128, chance threshold 15 %) with
  `--nets 512 --path-every 125`; the file numbers (and so the seeds) of the 130 files are not given here, so a
  regenerated zoo is of the same kind but not the same networks.
- **The fine-tuned checkpoint `ft_early_300`.** Its program is here (`src/finetune_on_states.py`, command in
  `docs/REPRODUCE.md`, section 4.9), and it needs only the 300M checkpoint and the zoo of the 300M model, not the
  missing training code. But the original run stopped after 90 minutes (10,708 steps; the command line was not
  recorded, the settings are those stated in the program), read every 4th file of a zoo whose file numbers are not
  given here (18,429 networks), and a repeat with another seed of the fine-tuning gave a worse model than the
  original 300M checkpoint (1,230 against 915 steps on the exploration runs). A re-made checkpoint is therefore not
  expected to give the `ft_early_300` rows; those rows can be checked only against the shipped curve files.
- **The 30M training.** Three consecutive runs of `src/train.py` with copies of the checkpoint between them; the
  settings are recorded, the command lines are not, and one segment (steps 11,700 to 12,400) has no journal.
- **The zoo used by the linear-filter control.** It had at least 8,192 networks (more than the 4,095 networks of the
  zoo of the 30M model); which folder was used is not recorded.
- **The 3,060 reproduction** has a result file but no log.
- The controls, the noise-level runs at levels other than 0.4, the linear filter and the rule-alone runs only
  printed their numbers in the original runs; this repository's programs also save them.

## Where the post's wording and the code differ

These are differences between the post's wording and what the code and logs show. The numbers in the tables above are
the ones the code produced.

1. "Shuffle the labels": the control does not draw a random permutation; it is the fixed cyclic shift c -> (c - 3) mod 10.
2. "Drop the denoiser, keep the step rule", 2,715 / 3,085: the two numbers come from two different step lengths
   (2,715 is the held-out median at length 0.009, whose test median is 3,115; 3,085 is the test median at length
   0.0125, whose held-out median is 2,805), and both test medians lie beyond 3,000 steps (these runs were 4,000 steps
   long), while appendix B says all runs are 3,000 steps long.
3. The reference "fixed-length step through the 300M denoiser", 920 / 950, uses length 0.0125; the post's rule uses
   0.018, which gives 840 / 925 on the same seeds.
4. "Fine-tune a network from the training zoo": the control trains 16 fresh networks with the zoo recipe
   (`make_zoo.make_shard`) rather than taking networks from the zoo; and 2,380 is the test median of an earlier run of
   the same program; a rerun gave 2,455 (13 of 16), the shipped third run 2,315 (13 of 16). The data table of the
   post still says that latent optimization was not run from a zoo-trained network; it was (the "latent" rows of the
   third run, table "Pretrained start" above).
5. The figure "How much denoising?" combines two programs: level 0 is Adam without the denoiser over 4,000 steps (`step_rule_without_denoiser.py`,
   no accuracy recorded at step 100); the other levels are `through_denoiser.py`.
6. The noise level 0.4 was found on the CIFAR-10 exploration seeds and only confirmed on held-out tasks; on held-out
   tasks 0.5 was as good or slightly better, and that grid was not extended beyond 0.5. "Grids extended until the
   optimum was inside" holds for the Adam step and the fixed step length.
7. Appendix A's training description (gradient at the noisy point, switched off in 10 % of examples) describes the 300M
   model. The 30M model was trained from the start with the gradient at the denoiser's estimate, a memory input, half
   of each batch made of its own optimization states and an Adam step inside, later with a 64-step unroll.
8. "A step is 3.9x more expensive" is the one-network ratio; with 50 networks it is 3.5x.
9. Four Hugging Face models were tried for the large-model table; one (pythia-14m) is left out of the table because
   two of its tensors are not covered by Theta.
10. "Roughly 3,400 networks per GPU-hour" is the top of the measured range 3,000-3,400.
11. ViT-Tiny: the post says that the best step through the denoiser is at the lower edge of its grid, which is being
    extended. The grid was extended to 0.01 / 0.03 / 0.1 / 0.3, and the best step, 0.03 (61.0 %), is inside it (table
    "ViT-Tiny on CIFAR-10" above).
