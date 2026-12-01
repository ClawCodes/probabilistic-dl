# HW4: Conditional flow matching, from two moons to MNIST

This project trains **conditional flow matching (CFM)** generative models (Day 21 lecture notes) on a 2-D toy problem (two moons) and then on MNIST. It studies how design choices affect sample quality, sampling cost, and memorization:

- how noise is paired with data during training (independent vs. minibatch OT coupling)
- how t is sampled during training (uniform vs. logit-normal)
- the ODE solver and the number of steps used to generate samples
- the network architecture (small U-Net vs. MLP)
- the training-set size (memorization)

This README is the handoff: how to run the code, what every experiment compares, and how to read every figure, including the terms used in legends.

---

## 1. How to run

Run commands from `HW4/`:

```bash
uv run python -m src.run --experiment all            # toy + MNIST (~2 h on an Apple M3, mostly MNIST)
uv run python -m src.run --experiment toy            # toy only (~2 min on CPU)
uv run python -m src.run --experiment mnist          # MNIST only (downloads MNIST to data/ on first run)
uv run python -m src.run --experiment all --quick    # smoke test: small datasets, short training (~15 min)
```

Flags:
- `--quick` writes everything to `outputs_quick/` (figures in `outputs_quick/figs/`) and leaves the report figures alone. It uses MNIST training sets of 100/1k/5k (5k stands in for 60k), 1,500 steps per model, and 500 samples per evaluation.
- `--retrain` ignores cached weights.
- `--main-arch unet|mlp|mlp_wide` fixes the network used for MNIST experiments M1–M3. By default, the run picks the one with the lowest KID at NFE 100 in the architecture experiment.

Each run writes:
- `outputs/config.json`: the hyperparameters used.
- `outputs/metrics.json`: every number behind the figures, plus sanity checks.
- `outputs/weights/*.pt`: model checkpoints (with loss history) and the evaluation classifier.
- `outputs/evals/*.pt`: cached MNIST evaluations (samples, KID, nearest-neighbor distances).
- Figures in `latex/figs/`.

**Caching:** a checkpoint is reused only if it was trained with exactly the current settings; otherwise it's retrained. Evaluations are deleted automatically when their model is retrained. Rerunning to tweak a figure only costs the plotting time.

---

## 2. Flow matching in one paragraph

Convention (lecture notes): **t = 0 is noise, t = 1 is data.** Draw noise x₀ ~ N(0, I) and a data point x₁. The training path is the straight line x_t = t·x₁ + (1 − t)·x₀, whose velocity is x₁ − x₀. A network û_θ(x_t, t) is trained by regression to predict that velocity:

  **CFM loss** = E‖û_θ(x_t, t) − (x₁ − x₀)‖², with t drawn at random.

To **generate**, draw fresh noise and solve the ODE dx/dt = û_θ(x, t) from t = 0 to t = 1 with a numerical solver. The straighter the learned paths, the fewer solver steps are needed.

---

## 3. Data

### Two moons (toy, 2-D)
- Two interleaved half-circles with Gaussian noise (std 0.05), centered and scaled by 2 so they match the scale of N(0, I). `src/data.py: two_moons`.
- **Fixed splits:**
  - 1,000 training points (seed 0)
  - 1,000 test points (seed 1)
  - two extra sets of 2,000 points used only for evaluation (seeds 2 and 3)
- A finite, fixed training set is what makes "train vs. test loss" meaningful. Otherwise every batch would be new data.

### MNIST (real data)
- The 60,000 training and 10,000 test 28×28 grayscale digits, rescaled from [0, 255] to [−1, 1].
- **Training subsets** for the memorization and architecture experiments are class-balanced: n/10 images of each digit (`subset`).
- **Fixed evaluation sets:**
  - 2,000 random test images: the reference for KID, and the "test → nearest train" distances.
  - Another 2,000 test images for the test-loss curves.
- **Sampling noise:** every MNIST model starts from the same 2,000 noise images, so differences between models aren't due to sampling luck.

---

## 4. Models

There are four flow-matching networks (each takes x_t and t and returns a velocity the same shape as x) and one evaluation classifier.

| Model | Architecture | Params | Used in |
|---|---|---|---|
| **Toy MLP** | 3 hidden layers × 64 units, SiLU. Input: the 2-D point concatenated with a 32-d time embedding. | 10.7k | All toy experiments (T1, T2) |
| **Small U-Net** | Convolutional encoder–decoder: 28×28 → 14×14 → 7×7 and back up, with skip connections carrying each resolution's features to the decoder. Residual conv blocks with GroupNorm and SiLU; time embedding added in every block. Channels 32/64/64. | 0.61M | M4; main network for M1–M3 (lowest KID in M4) |
| **MLP** | 3 hidden layers × 272 units on the flattened 784-pixel image concatenated with a 128-d time embedding. Width chosen to match the U-Net's parameter count. | 0.61M | M4 only |
| **Wide MLP** | Same as MLP with 1,024 units per layer | 3.8M | M4 only |
| **Evaluation classifier** (not generative) | Small CNN: two conv blocks (32 then 64 channels, each followed by 2×2 max-pool) → 128-d feature layer → 10 classes. Trained once, 3 epochs, ~99% test accuracy. | ~0.47M | Its 128-d features are used for KID and feature-space distances; its predictions for the digit-frequency plot |

**Time embedding:** t is fed to every network as sinusoidal features of 1000·t (the transformer-style positional encoding). The U-Net passes these through a small MLP before adding them in each block. The MLPs concatenate them to the input.

**Why the matched MLP fails (expected finding):** the regression target x₁ − x₀ contains the noise x₀, which is 784 independent values. Near t = 0, the network must essentially pass its input through to the output. The matched MLP squeezes everything through 272 hidden units, which can't carry 784 independent numbers. The U-Net's skip connections pass the input through at full resolution, and the wide MLP (1,024 > 784) has room for it.

---

## 5. Training setup

All networks within a setting share **identical training settings**, so a comparison changes only the thing being compared.

| Setting | Toy | MNIST (all three networks) |
|---|---|---|
| Optimizer | AdamW, no weight decay | AdamW, no weight decay |
| Learning rate | 1e-3, cosine decay to 0 | 1e-3, cosine decay to 0 |
| Batch size | 256 | 128 (or the whole set when n = 100) |
| Optimizer steps | 10,000 | 10,000 (the same for every training-set size) |
| Gradient clipping | norm 1.0 | norm 1.0 |
| Loss logged | every 250 steps on the full train and test sets (5 noise draws) | every 500 steps on 2,000 training and 2,000 test images |

The **baseline** configuration is independent coupling with uniform t. Each experiment changes exactly one setting away from the baseline.

---

## 6. Glossary: terms used in legends and axes

### Training choices
- **Coupling / pairing:** how noise samples x₀ are matched with data samples x₁ in a training batch.
  - **independent:** pair them in the order drawn, i.e. randomly. This is the lecture's default; training lines cross a lot.
  - **OT (minibatch optimal transport):** within each batch, reorder the data so the total squared distance between partners is as small as possible. This is solved exactly with the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`). Partners are closer and lines cross less, so the learned paths are straighter (lecture §5–7).
- **t distribution:** the distribution of the random time t drawn for each training example.
  - **uniform:** t ~ U[0, 1], so every time is trained equally often.
  - **logit-normal:** t = sigmoid(z) with z ~ N(0, 1). It's bell-shaped on (0, 1) with zero density at both ends and a peak density of 1.6 at t = 0.5. Training effort shifts toward the middle of the path. It's not a normal distribution: it is a normal pushed through the sigmoid.
- **baseline (independent, uniform t):** the reference model. Every comparison plot shows it in blue under this exact label. It is the same trained model in every plot it appears in.

### Sampling choices
- **NFE (number of function evaluations):** how many times the network is called to generate a sample. It's the honest measure of sampling cost, because different solvers call the network a different number of times per step.
- **Solvers** (fixed step size dt = 1/steps):
  - **euler:** x ← x + dt·û(x, t). 1 NFE per step. Exact for straight paths.
  - **midpoint:** take a half step, evaluate the velocity there, and use it for the full step. 2 NFE per step.
  - **rk4 (classic 4th-order Runge–Kutta):** a weighted average of four velocity evaluations per step. 4 NFE per step.

  At a fixed NFE, rk4 takes ¼ as many steps as Euler, so curves start at NFE 1 (Euler), 2 (midpoint), and 4 (rk4).

### Metrics
- **W₂ (2-Wasserstein distance; toy):** the average distance points must move to turn the generated point cloud into the true one, computed exactly between 2,000 generated and 2,000 fresh true points. Lower is better.
- **Sampling noise floor (toy W₂ plots):** the W₂ between two independent sets of 2,000 *true* points. It is the best value any model can get with this many samples.
- **KID (kernel inception distance; MNIST):** how different the distributions of generated and real images are, compared in the classifier's 128-d feature space. It's an unbiased MMD² with the cubic kernel (x·y/d + 1)³, averaged over 50 random subsets, and shown as mean ± std (shaded band). Lower is better.
  - It's called "inception" because it normally uses Inception-v3 features; we use the MNIST classifier instead, so values aren't comparable to published numbers.
  - Features are rescaled by the RMS of the real features, so the scale doesn't depend on the classifier's activation sizes.
- **real vs. real (mean + 1 std):** a reference line on KID plots. It's the KID between training and test images, both real, so it is the level at which samples are indistinguishable from real data at this sample size.
- **Straightness S:** S = ∫ E‖(x₁ − x₀) − û(x_t, t)‖² dt along the model's own sampling paths (100 Euler steps), divided by E‖x₁ − x₀‖². S = 0 means every path is a straight line at constant speed; larger values mean more curved paths.
- **CFM loss (MSE per dim/pixel):** the training objective averaged over dimensions. Use it only for train-vs-test comparisons of the same model. It can't reach 0, because the target x₁ − x₀ is noisy. Its floor differs between settings: OT gives a much lower loss because its targets are less noisy, not because the model is better. So it doesn't rank models by sample quality.
- **Test CFM loss at fixed t:** the same loss on the test set with t fixed to one value, showing which parts of the path are hardest to learn.
- **d_gen and d_test (memorization):**
  - d_gen: for each generated image, the distance to its nearest training image.
  - d_test: the same for real test images, which is what a genuinely new image looks like.
  - d_gen ≈ d_test means samples are as novel as real unseen data.
  - d_gen ≪ d_test means the model copies training images.
  - d_gen ≫ d_test means samples are off the data manifold, i.e. poor quality.
- **pixel space vs. feature space:** distances computed on raw pixels (Euclidean distance between 784-d vectors in [−1, 1]) or on the classifier's 128-d features. Feature space is less sensitive to small shifts of a digit.
- **Predicted digit / fraction of samples:** the classifier's label for each generated image. A balanced model produces about 10% of each digit, shown by the dashed line.

---

## 7. Experiments

All comparisons change **one** setting away from the baseline.

### Toy (N(0, I) → two moons, toy MLP)
| ID | Comparison | Held fixed |
|---|---|---|
| **T1** | Coupling: baseline (independent) vs. OT | uniform t, network, training |
| **T2** | t distribution: baseline (uniform) vs. logit-normal | independent coupling, network, training |

All three toy models also get train vs. test loss curves.

### MNIST
| ID | Comparison | Held fixed |
|---|---|---|
| **M4** | Architecture: U-Net vs. MLP (same parameter count) vs. wide MLP. Each is trained on all 60k images (quality) and on 1k images (memorization). | baseline coupling and t, all training settings |
| **M1** | Coupling: baseline vs. OT (main network, 60k images) | everything else |
| **M2** | t distribution: baseline vs. logit-normal (main network, 60k images) | everything else |
| **M3** | Training-set size: 100, 1k, 10k, 60k images (main network) | the same 10,000 optimizer steps for every size, so small sets are revisited many more times |

M4 runs first because it picks the main network for M1–M3: the lowest KID at NFE 100. The U-Net is expected to win.

**Side diagnostic (no training):** how much minibatch OT shortens noise–data pairs at batch sizes 32, 128, 512, and 2048, in 2-D (two moons) vs. 784-D (MNIST). This tests the expectation that OT helps less in high dimension.

**Total:** 3 toy runs and 10 MNIST runs. The 60k and 1k runs of the main network are shared between M4 and M3.

---

## 8. Figures (`latex/figs/`)

### Toy
| File | What it shows | How to read it |
|---|---|---|
| `toy_loss_curves` | Train (solid) and test (dashed) CFM loss vs. optimizer step for all three toy models | Overlapping solid and dashed lines mean no overfitting. Don't compare levels between models: OT's floor is lower by construction. |
| `toy_trajectories` | Top row: 96 training pairs drawn as straight lines x₀ → x₁ (gray dots = noise, black crosses = data), independent vs. OT pairing. Bottom row: 300 learned sampling paths (100 Euler steps), colored by which moon they end on; S = straightness. | Independent pairing gives criss-crossing lines and curved learned paths. OT gives near-parallel lines and nearly straight paths (cf. lecture Figs. 14/15, 27/28). |
| `toy_vector_field` | Learned velocity û_θ(x, t) (gray arrows on a 17×17 grid) and 1,000 samples x_t (dots) at t = 0, 0.25, 0.5, 0.75, 1, for independent (top) and OT (bottom) coupling | Shows how noise is transported into the moons over time, and how the field differs between couplings |
| `toy_w2_vs_nfe` | **T1.** W₂ vs. NFE (log–log). Color = model (baseline, OT). Line style = solver (euler, midpoint, rk4). Dash-dot line = sampling noise floor. | Lower is better. Read left to right as "more sampling compute". A model with straight paths is already good at NFE 1. |
| `toy_time_sampling` | **T2.** Left: test CFM loss at fixed t (where the regression is hardest). Middle: the two training distributions of t. Right: W₂ vs. NFE, same encoding as above, for baseline vs. logit-normal. | Does putting training effort mid-path (middle) help where the loss is high (left), and does it improve samples (right)? |

### MNIST
| File | What it shows | How to read it |
|---|---|---|
| `mnist_arch` | **M4.** Left: KID vs. NFE (Euler, log–log) for U-Net, MLP and wide MLP, with ±1 std bands and the real-vs-real line. Right: 36 samples (NFE 100) from each network. | Lower KID is better. Samples show the gap directly. |
| `mnist_arch_memorization` | **M4, 1k training images.** Histograms of pixel-space d_gen (filled) vs. d_test (black outline), one panel per network | Filled mass left of the outline = copying; right of it = off-manifold samples |
| `mnist_kid_vs_nfe` | **M1 (left):** KID vs. NFE, baseline vs. OT. **M2 (right):** baseline vs. logit-normal. Euler, ±1 std bands, real-vs-real line. | Gaps at low NFE show which setting allows cheaper sampling |
| `mnist_samples_nfe` | **M1.** 16 samples at NFE 1, 2, 4, 16, 100, baseline (top) vs. OT (bottom). Each grid position uses the same starting noise everywhere. | Read across a row to see a sample sharpen as steps increase. Read down to compare couplings from identical noise. |
| `mnist_trajectory` | **M1.** One sample's path from noise (t = 0) to digit (t = 1), shown at t = 0, 0.1, …, 1, for baseline and OT | Where along the path the digit becomes visible |
| `mnist_loss_curves` | Train (solid) vs. test (dashed) CFM loss for the main baseline, OT, logit-normal, and the other architectures | Overfitting appears as dashed above solid. Levels aren't comparable across couplings. |
| `mnist_loss_vs_t` | **M2.** Test CFM loss at fixed t, baseline vs. logit-normal | Which t regions each model learned better |
| `mnist_ot_batch` | **Side diagnostic.** Mean ‖x₁ − x₀‖² with OT pairing divided by the same with independent pairing, vs. batch size, for two moons (2-D) and MNIST (784-D). Dash-dot line at 1 = no shortening. | Far below 1 = OT shortens pairs a lot (2-D). Near 1 = OT barely changes anything (MNIST). |
| `mnist_memorization_hist` | **M3.** d_gen (filled) vs. d_test (outline) for each training-set size. Top row: pixel space; bottom row: feature space. | As n shrinks, does the filled histogram shift left of the outline (copying)? |
| `mnist_nn_pairs` | **M3.** 12 generated samples, each above its nearest training image, for the smallest (100) and largest (60k) training sets | Near-identical pairs mean memorization |
| `mnist_memorization_summary` | **M3.** Left: KID (NFE 100) vs. training-set size. Middle: median d_gen ÷ median d_test vs. size (pixel solid, feature dashed; 1 = as novel as test data). Right: final train (solid) and test (dashed) CFM loss vs. size. | Copying shows as a ratio well below 1 and a test loss above train at small n |
| `mnist_class_hist` | Fraction of samples (NFE 100) the classifier labels as each digit, for every MNIST model in the comparisons. Dashed line = 0.1 (balanced). | Large deviations mean the model over- or under-produces some digits |

---

## 9. Known limitations and caveats

- **KID uses our own classifier, not Inception**, so values are only comparable within this project.
- **Nearest-neighbor distances are computed on the GPU** with a fast but slightly inexact formula. An image's distance to itself comes out around 0.04 instead of 0, against typical pixel distances of about 10. This doesn't affect conclusions.
- **The CFM loss isn't a quality metric** (see the glossary). Compare samples with W₂ and KID.
- **The two-moons models level off at W₂ ≈ 0.2**, above the noise floor (≈ 0.09). The remaining gap is model error of the small 3×64 network that more sampling steps don't remove.
- **The memorization sweep keeps the step budget fixed**, not the number of epochs. The 100-image model sees each image about 10,000 times, which is intended, because it makes memorization visible.

---

## 10. Code layout

| File | Contents |
|---|---|
| `src/data.py` | `two_moons`, fixed toy splits, MNIST loader (in [−1, 1]), class-balanced `subset` |
| `src/model.py` | Sinusoidal `time_embedding`, `MLPVelocity` (toy MLP, MLP, wide MLP), `SmallUNet` |
| `src/fm.py` | Coupling (`pair`), t sampling (`sample_t`), `cfm_loss`, fixed-step solvers (`integrate`, `sample`) |
| `src/metrics.py` | `w2_exact`, `straightness`, `ot_pairing_gain`, `kid`, `class_histogram`, `nn_distances` |
| `src/classifier.py` | Evaluation CNN, its training, and feature extraction (`embed`) |
| `src/run.py` | Configuration, training loop with caching, all experiments, and all figures |
