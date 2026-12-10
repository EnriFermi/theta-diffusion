# Diffusion and optimization have more in common than meets the eye

Code for the post of the same name: a diffusion model of trained networks, placed between the optimizer
and the weights, makes a small CNN reach its benchmark target in about 2.4x fewer gradient steps.

Author: Mikhail Akhtyrchenko. Post: https://enrifermi.github.io/2026/diffusion-and-optimization/. Models: https://huggingface.co/EnriFermi/theta-diffusion.

## The method

A small CNN (14,666 weights) is trained on CIFAR-10. Theta-200M (`weightspacelabs/theta-200M`) encodes its weights as
126 latent vectors of 128 numbers; the network's weights are base + decode(shell(z)), where shell rescales every
latent vector to norm sqrt(128) and z = a gives the initialization (a = the latents of the initial network). Theta's
authors showed "latent optimization": Adam on z. We trained a diffusion model on a zoo of trained networks (tasks
built from CIFAR-100 classes 0-79; CIFAR-10 is never used) and put its denoiser between the optimizer's variable y and
the weights (`src/through_denoiser.py`):

- the network on which the mini-batch loss is computed is the denoiser's estimate x̂0 = D(alpha(t) y, t) at a fixed
  noise level t = 0.4; the denoiser also receives the latents a of the initial network and the place of every chunk,
  and its task-gradient input is set to zero;
- the gradient of the loss goes back through the CNN, Theta's decoder and the denoiser to y, and the step is taken on y
  (Adam with step 0.075, or a normalized running mean of the gradients with fixed length 0.018); y starts at the
  initialization;
- the answer, on which accuracy is measured, is a running mean of the estimates x̂0 with coefficient 0.99 (corrected
  for the start); the baseline is measured likewise at a running mean (0.98) of its latents.

One step is one mini-batch gradient, as for Adam.

## Main result

Median number of steps to the target test accuracy (a check every 10 steps; mini-batches of 128).

| Task (runs) | Target | Tuned latent optimization (baseline) | Through the 300M denoiser, Adam step | Ratio |
|---|---|---|---|---|
| CIFAR-10 (50 seeds) | 66 % | 2,175 | 905 | 2.40x |
| Tasks from held-out CIFAR-100 classes (32 tasks) | 60 % | 840 | 325 | 2.58x |
| SVHN (32 seeds; baseline re-tuned on SVHN, our settings unchanged) | 66 % | 965 | 450 | 2.14x |

Both columns are measured at running means (0.98 for the baseline, 0.99 for ours); without averaging the baseline
needs 2,860 steps on CIFAR-10. On the held-out tasks the target is 60 % because at 66 % the baseline reaches the target
in only 17 of 32 runs within 3,000 steps (there: 1,530 against 655, ratio 2.34, with ours reaching it in 22 of 32).
On CIFAR-10 the published latent optimization needs 2,822 steps (our reproduction of the authors' setting: 3,060);
the baseline above is that method after our tuning (learning rate 0.05 instead of 0.03, averaging 0.98). With the
fixed-length step instead of Adam, the 300M denoiser needs 915 steps on CIFAR-10; the 30M denoiser with Adam needs
1,190.

With everything fixed beforehand, the same comparison on seeds not used before (CIFAR-10 7001-7050, held-out classes
8001-8032) gives 905 against 2,200 steps on CIFAR-10, ratio 2.43 (95 % bootstrap interval over runs 2.32-2.55), and
145 against 425 on the held-out classes at 60 %, ratio 2.93 (2.62-4.12). There the baseline ran with averaging 0.98
and 0.99, and, as written down before the runs, at every threshold the better of the two counts (at 66 % on CIFAR-10
that is 0.99: 2,200 against 2,220 steps). `python src/protocol_tables.py` prints the whole table; `docs/NUMBERS.md`,
"Final protocol on fresh seeds".

The noise level 0.4 was chosen on 16 exploration seeds of CIFAR-10 (the same task and test images as the first row,
other initializations and batches); the step sizes were chosen on held-out CIFAR-100 tasks (seeds 5001-5032). The
final seeds of the second and third rows took part in no choice.

`python src/make_post_data.py` recomputes this table from the shipped accuracy curves (about 30 seconds on a CPU; the
full installation is needed). Every other number of the post, with its command: `docs/NUMBERS.md`.

## What this work does not claim

- **Not faster on the wall clock.** A step through the 300M denoiser takes 42 ms on an H100 against 11 ms for latent
  optimization (one network). For this 14,666-weight network, plain latent optimization is still faster in time; the
  gain is in the number of task gradients only.
- **One architecture, small image tasks.** One small CNN on CIFAR-10, held-out CIFAR-100 classes and SVHN, and,
  with our settings untouched, MNIST, Fashion-MNIST, KMNIST and EuroSAT (the 300M denoiser with Adam needs 1.93x to
  3.42x fewer steps than the baseline tuned on each of them; `docs/NUMBERS.md`, "Four more tasks"). Nothing is shown
  for large networks; Theta-200M itself does not yet reconstruct the larger real models we tried. Put without
  retraining into the optimization of a small GPT-2 on text or a ViT-Tiny on CIFAR-10 (`src/transfer_probe.py`; the
  ViT on 4 runs: 61.3 against 61.1 % at step 1,000), the denoiser gives no gain over latent optimization: a denoiser
  needs a zoo of the architecture it works on.
- **The step rule is written by hand** (Adam or a normalized running mean). The denoiser decides what a point means,
  not how far to move.
- **Not "diffusion as an optimizer".** Nothing samples. Using the reverse process as the optimizer (Plan A,
  `src/reverse_process.py`) failed. The denoiser is used at one fixed noise level with its gradient input switched off,
  in a way it was not trained for; the noise level and the step sizes were found by search.
- **The denoiser has prior knowledge** of CIFAR-like tasks; the baseline starts from nothing. Baselines with equal
  prior knowledge (zoo-style networks fine-tuned with Adam on the weights, or with the tuned latent optimization
  itself) were measured on 16 seeds: they lead in the first few hundred steps and reach 66 % later than the baseline
  from a random start. A better way to fine-tune a pretrained network is not excluded.
- **The fine-tuned 300M denoiser** (`ft_early_300`, the "fine-tuned" rows of `docs/NUMBERS.md`) is one of three
  fine-tunings, chosen on exploration runs; the other two were worse than the original checkpoint. Its program is here
  (`src/finetune_on_states.py`), but a re-made checkpoint is not expected to repeat its numbers
  (`docs/REPRODUCE.md`, section 4.9).
- **Leakage between CIFAR-10 and CIFAR-100 is only partly removed.** The zoo excludes the CIFAR-100 images that are
  near copies of CIFAR-10 images up to brightness and contrast: 4 images (1 training, 3 test). Shifted or cropped
  copies are not detected.
- The 50 CIFAR-10 seeds behave almost alike; the uncertainty is in the number of tasks, and there are three.

Two smaller differences between the two sides: the baseline's running mean starts at the initialization without a
correction (so its accuracy in the first hundreds of steps is lower with averaging than without: 22.1 % against 24.1 %
after 100 steps), while ours leaves the start out; and our Adam step uses eps 1e-12 against the 1e-8 of
`torch.optim.Adam` in the baseline. Neither was varied.

## Quick start

```bash
pip install -r requirements.txt
python src/make_post_data.py                     # CPU, about 30 s: the table above from results/*_curves.pt
# with a GPU and the released 300M denoiser in runs/node_26295/checkpoint.pt:
python src/through_denoiser.py --run node_26295 --level 0.4 --lr 0.075 --seeds 4001 4050 --steps 4000 --tag final
```

The last command downloads Theta-200M (about 2.6 GB) and CIFAR on first use, takes about 15 minutes on an H100 and
prints the median steps to 66 % (875 on held-out images, 905 on test images). It overwrites the shipped curve file of
this row; copy `results/through_denoiser_node_26295_level0.4_adam0.075_final*` aside first to compare. Run the 50
seeds in one call: the batch order depends on the whole seed range. Full instructions, run times, memory and the path
"train everything from scratch": `docs/REPRODUCE.md`.

## The post, the models and the zoo

- the post: [Diffusion and optimization have more in common than meets the eye](https://enrifermi.github.io/2026/diffusion-and-optimization/);
- the 300M and the 30M denoiser: https://huggingface.co/EnriFermi/theta-diffusion. From the root of this repository,
  `hf download EnriFermi/theta-diffusion --include "runs/*" --local-dir .` puts `runs/node_26295/checkpoint.pt`
  (1.3 GB) and `runs/base_16x64/checkpoint.pt` (0.6 GB) in place;
- the zoo of the 300M model, `zoo/train/`, is not published: it is regenerated by `src/make_zoo.py` in about
  20 GPU-hours (`docs/REPRODUCE.md`, section 4).

## Layout

    src/                          all code; run programs from the repository root as python src/<program>.py
      latent.py                   Theta as a differentiable map latents -> weights for a batch of networks
      tasks.py                    the small CNN, CIFAR data, tasks built from CIFAR-100 classes
      diffusion.py                the denoiser (transformer over the 126 chunks), noise schedule, Adam direction,
                                  running mean; Plan A procedures (reverse process, denoiser as optimizer)
      benchmark.py                Theta's benchmark: tasks, initializations, latent optimization, reverse process runs
      near_duplicates.py          CIFAR-100 images that are near copies of CIFAR-10 images (excluded from the zoo)
      prepare_svhn.py             SVHN .mat files -> data/svhn/svhn.pt
      prepare_other_images.py     MNIST, Fashion-MNIST, KMNIST, EuroSAT in the same form (option --other)
      make_zoo.py                 the zoo: networks trained on random tasks from CIFAR-100 classes 0-79
      train.py                    training of the 30M denoiser (one GPU; includes the Plan A training options)
      train_node.py               training of the 300M denoiser (several GPUs)
      convert_node_checkpoint.py  how the released 300M file was made from its raw training checkpoint
      through_denoiser.py         THE METHOD; also the controls of "Take it apart" (--variant, --permute,
                                  --batch-times, --off-at), --decay (fixed budget), --other (more image tasks)
      latent_adam.py              the baseline (Theta's latent optimization, with averaging); the Plan A hybrid
      baseline.py                 reproduction of the numbers of Theta's notebook
      reverse_process.py          Plan A: the reverse process as an optimizer ("Plan A stalls")
      step_rule_without_denoiser.py  the step rules on the latents without the denoiser (controls)
      linear_filter.py            control: a Wiener filter with the zoo covariance instead of the denoiser
      pretrained_finetune.py      control: fine-tuning zoo-style networks on CIFAR-10
      step_time.py                time per step
      population_probe.py         can Theta-200M reconstruct larger Hugging Face models (appendix table)
      transfer_probe.py           the denoiser in the optimization of a GPT-2 or a ViT, without retraining
      finetune_on_states.py       fine-tuning the denoiser on the states of its own optimization (ft_early_300)
      make_post_pictures.py       data of the pictures of the post (GPU)
      make_post_data.py           the numbers of the main-result figures from the saved accuracy curves; picture data
      protocol_tables.py          fresh-seed table, controls, fixed budget, pretrained start, denoiser taken
                                  out after step K, four more tasks, ViT-Tiny
    results/                      result files; those marked "shipped" in docs/NUMBERS.md are included
    figures/                      image files written by the programs
    docs/REPRODUCE.md             from a clean machine to every number: downloads, commands, time, memory
    docs/NUMBERS.md               every number of the post -> command -> result file
    MODEL_CARD.md                 the two denoisers
    data/, zoo/, runs/            created by the programs (not part of the repository)

The programs draw no plots of the post's figures; the post draws them in the browser from `results/post_data.json`.

## License and citation

Code: MIT (`LICENSE`). Cite with `CITATION.cff`. Theta-200M is by Weight Space Labs (https://weightspacelabs.ai/theta/).
