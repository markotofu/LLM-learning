/* ML Atlas – content: hyperparameter tuning in depth (random search on a budget, successive halving and Hyperband,
 * an order for tuning neural networks, noise between runs, TPE and Optuna). */
(function (global) {
  const MLA = (global.MLA = global.MLA || {});

  MLA.content.add([
  // =====================================================================================
  {
    id: 'hyperparameter-tuning', branch: 'dl', title: 'Hyperparameter Tuning: Search, Early Stopping and Noise', short: 'Hyperparameter Tuning', level: 2, minutes: 55,
    prereqs: ['cross-validation', 'training-loop', 'optimizers'], softPrereqs: ['stat-inference'],
    tags: ['hyperparameters', 'hyperparameter tuning', 'hyperparameter optimization', 'hpo', 'random search', 'grid search', 'quasi-random search', 'successive halving', 'hyperband', 'asha', 'bohb', 'early stopping', 'pruning', 'learning rate', 'batch size', 'linear scaling rule', 'weight decay', 'warmup', 'tuning playbook', 'random seeds', 'seed variance', 'paired comparison', 'optuna', 'tpe', 'population-based training', 'hyperparameter importance'],
    summary: 'How to find good settings on a fixed budget: why random search beats a grid, successive halving and Hyperband for stopping weak runs early, an order for tuning neural networks (learning rate first), telling a real gain from seed noise with paired runs, and TPE with Optuna.',
    why: `Hyperparameters can matter as much as the model itself: the same network trains well or not at all depending on its learning rate, and in 2018 Melis, Dyer and Blunsom found that standard LSTM language models, once carefully tuned and regularized, beat several newer architectures. Tuning costs compute, though, and every comparison is blurred by noise between runs. This lesson is about spending a fixed budget well: which settings to try and in what order, when to stop runs that are going nowhere, and how many repeated runs you need before believing that one setting really is better.`,
    objectives: [
      'Explain why random search beats a grid when only a few hyperparameters matter, and compute how many random trials reach the best 5% of a search space',
      'Run successive halving and Hyperband by hand: budgets, rungs, brackets and how many configurations survive each rung',
      'Tune a neural network in a sensible order: learning rate first, then batch size, schedule, weight decay and training length, starting from small runs',
      'Tell a real improvement from seed noise with repeated, paired runs, and estimate how many runs a decision needs',
      'Set up an Optuna study with the TPE sampler and a successive-halving pruner, and describe population-based training and hyperparameter importance'
    ],
    sections: [
      { type: 'text', title: "Tuning is spending a budget", md: `Every hyperparameter search answers three questions under a fixed budget of compute:

1. **Which configuration to try next.** A grid, random draws, or a method that learns from the results so far.
2. **How long to train each one.** Most configurations look weak long before they finish, so stopping them early frees budget for more.
3. **Whether a difference is real.** Two runs of the same configuration with different random seeds give different scores, so a small gain can be luck.

Earlier lessons cover the foundations, and this one builds on them without repeating them:

- [Validation & Cross-Validation](#/concept/cross-validation): parameters versus hyperparameters, k-fold cross-validation, \`GridSearchCV\`, \`RandomizedSearchCV\` and nested cross-validation.
- [Gaussian Processes & Bayesian Optimization](#/concept/gaussian-processes): a model of the score that chooses the next trial, with expected improvement.
- [The Training Loop](#/concept/training-loop): the learning-rate range test and early stopping with patience.
- [Optimizers](#/concept/optimizers): warmup, cosine decay and AdamW.
- [Generalization Theory](#/concept/learning-theory): why the best of many configurations looks better than it is.` },
      { type: 'text', title: "Random search beats a grid on a budget", md: `With a budget of 16 training runs and two hyperparameters, a grid tries 4 values of each, 4 × 4 = 16 combinations, while random search draws 16 configurations at random. If both hyperparameters mattered equally, the grid would do fine. They rarely do: for most models a few hyperparameters, usually led by the learning rate, decide most of the result. The grid then spends its budget repeating the same 4 values of the one that matters with different values of the one that does not, while random search tries 16 different values of each. Bergstra and Bengio (2012) found that on neural networks, random search over the same space found models as good as or better than a grid search, in a small fraction of the computation time.

A second argument holds whatever matters. Call a configuration good if it is in the best 5% of the search space. Each random trial lands there with probability 0.05, independently of the others, so:

$$ P(at least one of n trials in the best q) = 1 − (1 − q)ⁿ $$
$$ n ≥ ln(1 − p) / ln(1 − q) $$
:::where
n — the number of independent random trials
q — the fraction of the search space that counts as good, for example 0.05 for the best 5%
(1 − q)ⁿ — the chance that every one of the n trials misses the good fraction
p — the probability you want of at least one good trial, for example 0.95
ln — the natural logarithm
:::

With q = 0.05 and p = 0.95, n ≥ ln 0.05 / ln 0.95 = 58.4, so **59 trials**, close to the often-quoted 60, give a 95% chance of at least one configuration in the best 5%, however many hyperparameters there are. Two caveats: the best 5% is measured under the distribution you sample from, so it is only as good as the ranges and scales you chose; and the formula says nothing about how good the best 5% actually is.

Two refinements help in practice:

- **Sample on the right scale.** Learning rates, weight decay and regularization strengths matter in ratios, so draw their logarithm uniformly (\`loguniform\` in [Validation & Cross-Validation](#/concept/cross-validation)). A plain uniform draw between 0.0001 and 0.1 puts 90% of the trials above 0.01.
- **Quasi-random sequences** such as Sobol or Halton points cover the space more evenly than independent draws, without clumps or gaps. The tuning playbook described below recommends them while exploring, and Bayesian optimization for a final search that only maximizes the score.` },
      { type: 'chart', title: "The chance that n random trials reach the best 5%", md: `1 − 0.95ⁿ for budgets from 1 to 120 trials:`, after: `The chance climbs fast and then flattens: 10 trials give 40%, 20 give 64%, 60 give 95.4%, and doubling to 120 adds less than 5 points. The curve does not depend on how many hyperparameters there are, only on the fraction that counts as good. Aiming for the best 1% instead needs 299 trials for the same 95%.`, chart: {"kind":"line","x":[1,2,5,10,20,30,45,60,90,120],"series":[{"name":"at least one trial in the best 5%","y":[0.05,0.098,0.226,0.401,0.642,0.785,0.901,0.954,0.99,0.998]}],"xLabel":"number of random trials","yLabel":"probability","yMin":0,"yMax":1,"hlines":[{"y":0.95,"label":"95%"}]} },
      { type: 'code', title: "Grid against random when one hyperparameter matters", md: `A pretend validation loss in which the learning rate matters a lot and dropout hardly at all. Each search gets 16 trials over the same ranges: a 4 × 4 grid spread evenly from end to end, and 16 random draws. The learning rate is searched through its base-10 logarithm, so −3 means 10⁻³ = 0.001.`, code: `import numpy as np

def val_loss(log_lr, dropout):
    # a pretend model: the learning rate matters a lot, dropout barely
    return 0.30 + 0.08 * (log_lr + 2.7) ** 2 + 0.01 * (dropout - 0.3) ** 2

# search space: log10 of the learning rate from -5 to -1, dropout from 0 to 0.5
grid = np.array([(a, b) for a in np.linspace(-5, -1, 4) for b in np.linspace(0, 0.5, 4)])   # 4 x 4 = 16 trials
rng = np.random.default_rng(0)
rand = np.column_stack([rng.uniform(-5, -1, 16), rng.uniform(0, 0.5, 16)])                  # 16 random trials
print("first 4 trials, as (log10 of the learning rate, dropout):")
print("  grid:  ", [(round(float(a), 2), round(float(b), 2)) for a, b in grid[:4]])
print("  random:", [(round(float(a), 2), round(float(b), 2)) for a, b in rand[:4]])

for name, trials in [("grid", grid), ("random", rand)]:
    losses = val_loss(trials[:, 0], trials[:, 1])
    best = trials[losses.argmin()]
    print(f"{name}: {len(np.unique(trials[:, 0]))} distinct learning rates, "
          f"best loss {losses.min():.4f} at lr = {10 ** best[0]:.2g}")

# The same contest on 1000 problems, each with its best learning rate somewhere else
gap = {"grid": [], "random": []}
for _ in range(1000):
    best_log_lr = rng.uniform(-5, -1)
    above_best = lambda a, b: 0.08 * (a - best_log_lr) ** 2 + 0.01 * (b - 0.3) ** 2
    gap["grid"].append(above_best(grid[:, 0], grid[:, 1]).min())
    gap["random"].append(above_best(rng.uniform(-5, -1, 16), rng.uniform(0, 0.5, 16)).min())
print(f"loss above the best possible, mean of 1000 problems: grid {np.mean(gap['grid']):.4f}, "
      f"random {np.mean(gap['random']):.4f}")
print(f"random search got closer in {np.mean(np.array(gap['random']) < np.array(gap['grid'])):.0%} of them")`, after: `The grid tried only four learning rates, and the one nearest the best (about 0.002) was 0.0046, so its best loss is 0.3108. Random search tried 16 different learning rates and reached 0.3013, close to the minimum of 0.30. Over 1,000 problems with the best learning rate in a different place each time, random search ended about four times closer to the best possible loss (0.0028 against 0.0120 above it) and got closer in 79% of them. The grid spent 12 of its 16 trials on dropout values that barely matter.`, predict: {"type":"mcq","q":"Both searches get 16 trials. How many different learning rates does each one try?","options":["16 for both","4 for the grid, 16 for random search","4 for both","16 for the grid, 4 for random search"],"answer":1,"explain":"A 4 × 4 grid repeats each of its 4 learning rates with 4 dropout values. Random search draws a new learning rate in every trial, so all 16 differ.","expect":["grid: 4 distinct learning rates","random: 16 distinct learning rates"]} },
      { type: 'chart', title: "How close each search gets to the best value", md: `The same effect in general. One hyperparameter matters, its best value sits at a random point between 0 and 1, and each search gets k × k trials: a grid tries k values of it (each in the middle of one of k equal cells, the grid's most favourable layout), random search tries k × k. The chart shows the average distance from the best value to the closest value tried, over 2,000 random problems per budget:`, after: `With 4 trials the two are level (0.125 against 0.120). After that the grid improves like 1 / k and random search like 1 / (k × k): at 100 trials the grid is still 0.025 away on average, 5 times further than random search (0.005). Every extra unimportant hyperparameter makes this worse for the grid: with three hyperparameters, 100 trials give a grid fewer than 5 values of each.`, chart: {"kind":"line","x":[4,9,16,25,36,49,64,81,100],"series":[{"name":"grid (k × k trials)","y":[0.1254,0.084,0.0625,0.0502,0.0415,0.0355,0.0308,0.0278,0.0249]},{"name":"random search","y":[0.1201,0.0561,0.0305,0.0201,0.0134,0.0104,0.0078,0.0063,0.005]}],"xLabel":"number of trials","yLabel":"distance from the best value (log scale)","yLog":true} },
      { type: 'text', title: "Successive halving: stop weak runs early", md: `Training every configuration to the end is wasteful: a learning curve that is far behind after one epoch rarely ends up in front. **Successive halving** (Jamieson and Talwalkar, 2016) turns that observation into a procedure. Choose a unit of **budget** (epochs, training steps or training examples) and a reduction factor η, then:

1. Train n₀ configurations with a small budget r₀ each.
2. Rank them by validation loss and keep the best 1 in η of them.
3. Multiply the budget by η and continue training the survivors from their checkpoints.
4. Repeat until one configuration is left or the largest budget is reached.

Each round is called a **rung**. With η = 3 and 27 configurations starting at 1 epoch, 27 configurations train for 1 epoch, 9 for 3, 3 for 9 and 1 for 27:

$$ nᵢ = ⌊n₀ / ηⁱ⌋          rᵢ = r₀ · ηⁱ $$
:::where
i — the rung, counting from 0
n₀ — the number of configurations at the start
r₀ — the budget each configuration gets in the first rung, for example 1 epoch
η — "eta": the reduction factor; each rung keeps the best 1 in η, and 3 is a common choice
nᵢ — the number of configurations still training at rung i
rᵢ — the budget each of them has been trained to by rung i
⌊ ⌋ — round down to a whole number
:::

Each rung costs about the same, since nᵢ · rᵢ ≈ n₀ · r₀, so the total grows only with the number of rungs. Resuming the survivors from their checkpoints, the example costs 27 × 1 + 9 × 2 + 3 × 6 + 1 × 18 = 81 epochs, against 27 × 27 = 729 to train all 27 in full: nine times less, and every configuration still got a hearing.

The procedure makes one bet: that early rankings predict final ones. Configurations that learn slowly but end best, such as those with a small learning rate or strong regularization, can be cut in the first rung. scikit-learn's \`HalvingRandomSearchCV\` runs successive halving with the number of training examples as its default budget.` },
      { type: 'code', title: "Successive halving on simulated learning curves", md: `Each configuration has a validation-loss curve that falls from 1 toward its own floor at its own speed. The search sees neither: it only gets noisy measurements at the budgets it pays for. The first two lines show a few curves at 1 and at 27 epochs:`, code: `import numpy as np

def make_problem(rng, n):
    floor = rng.uniform(0.10, 0.50, n)        # the loss each configuration approaches with endless training
    tau = 10 ** rng.uniform(-0.5, 1.0, n)     # epochs it needs to get halfway there: from 0.3 to 10
    return lambda i, t: floor[i] + (1 - floor[i]) / (1 + t / tau[i])   # validation loss after t epochs

def successive_halving(loss, n, eta, max_epochs, rng, noise=0.02, show=False):
    alive, epochs, trained, spent, rung = list(range(n)), 1, 0, 0, 0
    while True:
        spent += len(alive) * (epochs - trained)            # survivors resume from their checkpoints
        measured = {i: loss(i, epochs) + rng.normal(0, noise) for i in alive}
        if show:
            print(f"rung {rung}: {len(alive)} configuration{'s' if len(alive) > 1 else ''} at {epochs} "
                  f"epoch{'s' if epochs > 1 else ''}, best measured loss {min(measured.values()):.3f}")
        if len(alive) == 1 or epochs >= max_epochs:
            return min(alive, key=measured.get), spent
        alive = sorted(alive, key=measured.get)[:max(1, len(alive) // eta)]
        trained, epochs, rung = epochs, min(epochs * eta, max_epochs), rung + 1

rng = np.random.default_rng(1)
loss = make_problem(rng, 27)
final = np.array([loss(i, 27) for i in range(27)])        # what full training would show; the search never sees it
print("loss after 1 epoch, configurations 0 to 4:  ", np.round([loss(i, 1) for i in range(5)], 3))
print("loss after 27 epochs, configurations 0 to 4:", np.round(final[:5], 3))
winner, spent = successive_halving(loss, 27, 3, 27, rng, show=True)
print(f"winner: configuration {winner}, loss {final[winner]:.3f} after 27 epochs, "
      f"rank {int((final < final[winner]).sum()) + 1} of 27")
print(f"cost: {spent} epochs, against {27 * 27} to train all 27 for 27 epochs")

# 500 more problems: successive halving against 3 configurations trained in full (also 81 epochs)
sh, full, found = [], [], 0
for _ in range(500):
    loss = make_problem(rng, 27)
    final = np.array([loss(i, 27) for i in range(27)])
    w, _ = successive_halving(loss, 27, 3, 27, rng)
    sh.append(final[w] - final.min())
    full.append(final[:3].min() - final.min())
    found += final[w] == final.min()
print(f"500 problems, loss above the best of the 27: successive halving {np.mean(sh):.3f}, "
      f"3 full runs {np.mean(full):.3f}")
print(f"successive halving found the very best configuration in {found / 5:.0f}% of them")`, after: `The first rung cut 18 of the 27 configurations on one epoch of evidence, and the search still ended on the configuration that is best after 27 epochs, for 81 epochs of training instead of 729. It does not always: over 500 problems it found the very best configuration 62% of the time. Its choice was on average 0.010 above the best final loss, against 0.108 for spending the same 81 epochs on 3 configurations trained in full. Many configurations judged roughly beat a few judged exactly.`, predict: {"type":"mcq","q":"27 configurations start with 1 epoch each. Every rung keeps the best third and triples the budget. How many configurations are still training at 9 epochs?","options":["9","3","1","13"],"answer":1,"explain":"27 at 1 epoch, 9 at 3 epochs, 3 at 9 epochs and 1 at 27 epochs: each rung divides the number of configurations by η = 3 and multiplies the budget by 3.","expect":["rung 2: 3 configurations at 9 epochs"]} },
      { type: 'demo', title: "Step through: successive halving", demo: 'walk-successive-halving' },
      { type: 'text', title: "Hyperband: hedging the bet on early rankings", md: `Successive halving leaves one choice open. With a fixed budget, it can start many configurations with a tiny budget each, or a few with a larger one. Many configurations explore more but are ranked on less evidence; when early rankings mislead, a larger first budget is safer, and you cannot know in advance which case you are in. **Hyperband** (Li and colleagues, 2018) does not choose: it runs several successive halvings, called **brackets**, from the most aggressive to plain random search with every configuration trained in full.

$$ s_max = ⌊log_η R⌋ $$
$$ n = ⌈(s_max + 1) · ηˢ / (s + 1)⌉          r = R / ηˢ $$
:::where
R — the largest budget one configuration can get, for example 81 epochs
η — the reduction factor used inside every bracket, usually 3
log_η R — the logarithm of R to base η: how many times R can be divided by η
s_max — the number of halvings in the most aggressive bracket
s — the bracket, from s_max (many configurations, tiny budgets) down to 0 (a few, each trained in full)
n — the number of configurations the bracket starts with
r — the budget each of them gets in the bracket's first rung
⌈ ⌉ — round up to a whole number
:::

Each bracket then runs successive halving from n configurations with budget r. The brackets cost about the same, so Hyperband spends as much on its cautious brackets as on its aggressive one: if early rankings mislead, the cautious brackets still catch the slow starters, and if they do not, the aggressive bracket has tried many more configurations. On the deep learning and kernel problems in the paper, Hyperband was on some problems more than ten times faster than the random search and Bayesian optimization methods it was compared with.

Two descendants are what most tools run today. **ASHA** (asynchronous successive halving, Li and colleagues, 2020) removes the waiting: rather than finishing a whole rung before promoting anyone, a worker promotes a configuration as soon as it is in the top 1 in η of the results seen so far at its rung, so many machines stay busy. Ray Tune and Optuna's \`SuccessiveHalvingPruner\` use it. **BOHB** (Falkner and colleagues, 2018) keeps Hyperband's brackets but proposes new configurations with a model of the results so far, like TPE below, instead of at random.` },
      { type: 'code', title: "Hyperband's brackets for R = 81 and η = 3", md: `The brackets Hyperband runs when the largest budget is 81 epochs and η = 3, listed rung by rung as configurations at epochs:`, code: `import math

def hyperband_brackets(R, eta):
    s_max = 0
    while eta ** (s_max + 1) <= R:                       # s_max = floor(log_eta(R)), in whole numbers
        s_max += 1
    brackets = []
    for s in range(s_max, -1, -1):
        n = math.ceil((s_max + 1) * eta ** s / (s + 1))  # configurations the bracket starts with
        r = R // eta ** s                                # epochs each gets in its first rung
        brackets.append((s, [(n // eta ** i, r * eta ** i) for i in range(s + 1)]))
    return brackets

total_configs = total_epochs = 0
for s, rungs in hyperband_brackets(R=81, eta=3):
    cost = sum(n * r for n, r in rungs)                  # every rung trains its configurations from scratch
    total_configs += rungs[0][0]
    total_epochs += cost
    print(f"bracket s = {s}: " + ", ".join(f"{n} at {r}" for n, r in rungs) + f"   ({cost} epochs)")
print(f"{total_configs} configurations tried for {total_epochs} epochs, "
      f"the cost of {total_epochs / 81:.1f} full runs of 81 epochs")`, after: `The five brackets start with 81, 34, 15, 8 and 5 configurations and cost between 351 and 405 epochs each, 1,902 in all: the price of 23.5 full runs buys 143 configurations, from 81 judged after a single epoch to 5 trained in full. The first bracket is the successive halving above, and the last is plain random search with full training. Resuming the survivors from checkpoints, instead of training every rung from scratch as counted here, makes every bracket cheaper still.` },
      { type: 'check', question: {"type":"mcq","q":"Why does Hyperband run several brackets instead of only its most aggressive successive halving?","options":["Rankings after a tiny budget can mislead, and brackets that start fewer configurations with more budget protect slow starters","Every bracket uses a different random seed, which averages out noise","The most aggressive bracket costs far more than the others","Brackets with s = 0 train faster"],"answer":0,"explain":"The aggressive bracket tries the most configurations but ranks them on the least evidence. Running cautious brackets too, at about the same cost each, hedges against early rankings that mislead."} },
      { type: 'text', title: "Tuning a neural network: an order that works", md: `A neural network has dozens of settings, and searching all of them at once wastes the budget. Google's **Deep Learning Tuning Playbook** (Godbole, Dahl, Gilmer, Shallue and Nado, 2023) describes how experienced practitioners go about it, and this section follows its advice.

**Start simple and improve in rounds.** Begin from a configuration known to work on a similar problem (an architecture from a related paper, AdamW or SGD with momentum, a constant learning rate) and change one thing per round. Within a round, the playbook sorts the hyperparameters into three kinds:

- **scientific**: the ones whose effect the round measures, such as the number of layers;
- **nuisance**: the ones that must be re-tuned for every value of the scientific ones, or the comparison is unfair; the learning rate is almost always one of them, because a deeper network may want a different rate;
- **fixed**: held constant during the round, so its conclusions only hold at those values.

Most rounds are **exploration**, aimed at learning which settings matter and how; only the last is **exploitation**, which simply maximizes the validation score. A sensible order for the settings themselves:

1. **The learning rate first.** It usually matters most, and its best value depends on almost everything else. Sweep it on a log scale, for example from 0.00001 to 0.1 with a factor of about 3 between values (the range test in [The Training Loop](#/concept/training-loop) is a quick start), and widen the range whenever the best value lands on an edge.
2. **The batch size, for speed.** The playbook chooses the batch size to make training fast on the hardware, not to improve the validation score: with the other settings re-tuned and enough training steps, about the same result is reachable with any batch size. But the best learning rate moves with the batch size, as the sample below shows, so after changing the batch size, re-tune the learning rate, the momentum and the regularization. As a first guess, the **linear scaling rule** multiplies the learning rate by the same factor as the batch; Goyal and colleagues trained ResNet-50 on ImageNet this way with batches of up to 8,192 images, using a warmup. For adaptive optimizers such as Adam, a square-root rule has been proposed instead (Malladi and colleagues, 2022). Past some batch size, neither holds.
3. **The schedule.** Add warmup and a decay to near zero, linear or cosine (see [Optimizers](#/concept/optimizers)); the playbook uses these two as defaults and calls the best family of schedules an open question. With a schedule in place, its peak is the learning rate to tune. Warmup mainly prevents instability at the start, which often allows a higher peak.
4. **Weight decay and other regularization.** Search weight decay on a log scale too, together with the learning rate: in PyTorch's AdamW each step shrinks the weights by learning rate × weight decay, so changing one changes the effective strength of the other. Dropout, label smoothing and data augmentation belong to the same round.
5. **The training length.** Fix the number of steps for a round instead of tuning it: the schedule depends on it (a cosine decay reaches its minimum at the last step), so stopping early cuts the decay short. Rather than early stopping, the playbook saves checkpoints during each run and picks the best one afterwards (retrospective checkpoint selection). When compute is the limit, tune in rounds: short runs first to find the right region, then fewer, longer runs around it.
6. **Scale up from small runs.** Tune on a smaller model, a subset of the data or shorter runs, then confirm at full scale with a narrow sweep around the values found. Expect the learning rate not to transfer exactly: in the usual parametrization, the best rate shifts as networks get wider. μP (Yang and colleagues, 2022) changes how initial weights and learning rates scale with width so that the best rate stays roughly put, which lets a small model's tuning carry over.` },
      { type: 'code', title: "The best learning rate moves with the batch size", md: `Linear regression trained with mini-batch SGD for the same 2 epochs at four batch sizes, trying 13 learning rates from 2⁻¹² to 1. The last column keeps the rate that was best at batch 8, as if the batch size had been changed without re-tuning:`, code: `import numpy as np

rng = np.random.default_rng(0)
n, d = 2048, 20
scales = np.linspace(0.3, 1.5, d)                     # features on different scales
w_true = rng.normal(size=d)
X, X_val = rng.normal(size=(n, d)) * scales, rng.normal(size=(1000, d)) * scales
y = X @ w_true + rng.normal(0, 0.5, n)
y_val = X_val @ w_true + rng.normal(0, 0.5, 1000)
print("2048 training examples x 20 features; the first one:", X[0, :3].round(2), "... target", round(float(y[0]), 2))

def train(lr, batch, epochs=2):
    order_rng, w = np.random.default_rng(1), np.zeros(d)
    for _ in range(epochs):
        order = order_rng.permutation(n)
        for k in range(0, n, batch):
            b = order[k:k + batch]
            w -= lr * 2 * X[b].T @ (X[b] @ w - y[b]) / len(b)    # one SGD step on the mean squared error
            if np.abs(w).max() > 1e6:
                return np.inf                                 # diverged
    return np.mean((X_val @ w - y_val) ** 2)                  # validation MSE

rates = 2.0 ** np.arange(-12, 1)                              # 0.00024 up to 1, a factor of 2 apart
best = []
print("batch  steps   best rate   its MSE   MSE at rate 0.0156")
for batch in [8, 32, 128, 512]:
    mse = np.array([train(lr, batch) for lr in rates])
    best.append(rates[mse.argmin()])
    print(f"{batch:5d}  {2 * n // batch:5d}   {best[-1]:9.4f}   {mse.min():7.3f}   {train(2.0 ** -6, batch):10.3f}")
print("best rates:", ", ".join(f"{r:.4f}" for r in best))
print(f"one step further, rate 0.5 at batch 512: validation MSE {train(0.5, 512):.0f}")`, after: `Up to batch 128, four times the batch gives four times the best learning rate (0.0156, 0.0625, 0.25) and the same validation error, about 0.27: the linear scaling rule at work. At batch 512 the best rate stops growing, because the next one, 0.5, is already unstable (an error of 130), and with only 8 steps the error rises to 0.316. The last column is the cost of not re-tuning: keeping batch 8's rate makes the error grow from 0.266 to 8.68 as the batch grows. Real networks follow the same pattern less neatly, which is why the learning rate is re-tuned whenever the batch size changes.`, predict: {"type":"mcq","q":"With the same 2 epochs, batch 8 trains best at a learning rate of about 0.016. Which rate will be best at batch 32?","options":["The same, about 0.016","About 4 times larger, 0.0625","About 4 times smaller, 0.004","Any of them works equally well"],"answer":1,"explain":"Four times the batch means four times fewer steps, each with a less noisy gradient, so each step can be about four times larger: the linear scaling rule. It breaks down once the rate reaches the stability limit, as batch 512 shows.","expect":["best rates: 0.0156, 0.0625"]} },
      { type: 'check', question: {"type":"tf","q":"After doubling the batch size, the learning rate that was best before is still the one to use.","answer":false,"explain":"The best learning rate moves with the batch size, so it must be re-tuned. The linear scaling rule (double the batch, double the rate) is only a first guess, and it stops working for very large batches."} },
      { type: 'text', title: "Noise between runs", md: `Train the same configuration twice with different random seeds and the scores differ. The seed sets the initial weights, the order of the batches, the dropout masks and the augmentations, and some GPU operations vary from run to run even with a fixed seed. Bouthillier and colleagues (2021) found that the variance from data sampling, weight initialization and hyperparameter choices changes benchmark results markedly, and that comparisons become more reliable when repeated runs vary all of these sources rather than the seed alone. Three habits keep this noise from deciding for you:

- **Repeat runs.** Judge a configuration by several seeds, and report the mean and the spread (a standard deviation or a confidence interval), never the best seed. The tuning playbook suggests re-running the best trial with several seeds to measure this variance, at least after major changes to the training pipeline.
- **Pair the seeds.** Run both configurations with the same seeds. Two runs that share a seed share part of their luck (the same initial weights, the same batch order), and the per-seed differences B − A cancel it. A paired comparison of 5 seeds can be far more sensitive than two independent groups of 5, as the sample below shows.
- **Distrust the winner of a big search.** The best of 100 noisy scores is optimistic, for the reasons in [Generalization Theory](#/concept/learning-theory) and in the grid search example of [Validation & Cross-Validation](#/concept/cross-validation). Re-run it with fresh seeds, and keep a test set that no tuning decision has touched.` },
      { type: 'code', title: "Paired seeds make a small gain visible", md: `Configuration B is truly 0.3 accuracy points better than A. Each run's score is the configuration's true accuracy, plus luck that belongs to the seed (the same for A and B when they use the same seed, with a standard deviation of 0.5 points), plus a little luck of its own (0.15 points):`, code: `import numpy as np

rng = np.random.default_rng(3)
seeds, gain = 5, 0.3            # B is truly 0.3 accuracy points better than A

def run_both(rng):
    luck = rng.normal(0, 0.5, seeds)                    # a seed's luck (initialization, data order), shared by A and B
    a = 91.0 + luck + rng.normal(0, 0.15, seeds)        # plus a little luck of each run's own
    b = 91.0 + gain + luck + rng.normal(0, 0.15, seeds)
    return a, b

a, b = run_both(rng)
print("seed     A       B     B - A")
for s in range(seeds):
    print(f"{s}     {a[s]:.2f}   {b[s]:.2f}   {b[s] - a[s]:+.2f}")
diff = b - a
se_unpaired = np.sqrt(a.var(ddof=1) / seeds + b.var(ddof=1) / seeds)   # two means, each with its own spread
se_paired = diff.std(ddof=1) / np.sqrt(seeds)                          # the spread of the per-seed differences
print(f"mean of B - A: {diff.mean():+.2f}")
print(f"standard error, unpaired: {se_unpaired:.2f}   paired: {se_paired:.2f}")

# Repeat the whole experiment 2000 times: how often is B ahead by more than 2 standard errors?
hits = {"unpaired": 0, "paired": 0}
for _ in range(2000):
    a, b = run_both(rng)
    d = b - a
    hits["unpaired"] += d.mean() > 2 * np.sqrt(a.var(ddof=1) / seeds + b.var(ddof=1) / seeds)
    hits["paired"] += d.mean() > 2 * d.std(ddof=1) / np.sqrt(seeds)
print(f"B shown better in 2000 experiments: unpaired {hits['unpaired'] / 20:.0f}%, paired {hits['paired'] / 20:.0f}%")
print("pairing detected the gain more often:", hits["paired"] > hits["unpaired"])

# Seeds needed for 80% power at 95% confidence: n = (1.96 + 0.84)^2 * s^2 / gain^2
s_paired = np.sqrt(2) * 0.15                       # spread of B - A when the seed's luck cancels
s_unpaired = np.sqrt(2) * np.sqrt(0.5 ** 2 + 0.15 ** 2)
for name, s in [("paired", s_paired), ("unpaired", s_unpaired)]:
    print(f"seeds needed, {name}: {int(np.ceil((1.96 + 0.84) ** 2 * s ** 2 / gain ** 2))}")`, after: `On these five seeds B is ahead by 0.24 points on average, yet A won on seed 4: one pair of runs could have pointed the wrong way. Treated as two independent groups, the difference has a standard error of 0.58, about twice the gain itself, so the comparison cannot tell. Paired, the luck that the two runs of a seed share cancels, and the standard error drops to 0.15. Repeating the whole experiment 2,000 times, the unpaired comparison showed B ahead by more than 2 standard errors in 7% of them, the paired one in 85%. The last two lines use the formula of the next section: 4 paired seeds give 80% power for this gain, against 48 unpaired.`, predict: {"type":"mcq","q":"A and B are run with the same 5 seeds, and B is truly 0.3 points better. Which comparison shows the gain more reliably?","options":["The two means, each with its own spread","The per-seed differences B − A (a paired comparison)","Both are equally reliable","Neither: 5 seeds can never show a 0.3 point gain"],"answer":1,"explain":"Runs with the same seed share most of their luck, and the per-seed differences cancel it. Their spread, and so the standard error, is much smaller than that of either group.","expect":["pairing detected the gain more often: True"]} },
      { type: 'text', title: "How many runs a decision needs", md: `The power calculation for A/B tests in [Statistical Inference](#/concept/stat-inference) answers "how many seeds?":

$$ n ≈ (z_α + z_β)² · s² / δ² $$
:::where
n — the number of seeds, that is runs of each configuration
δ — "delta": the smallest gain worth detecting, in the units of the score
s — the standard deviation of the per-seed differences B − A for a paired comparison; for independent runs, √2 times the spread of single runs
z_α — 1.96, for a two-sided test at 95% confidence
z_β — 0.84, for 80% power: the chance of detecting a real gain of size δ
(z_α + z_β)² — 2.8² = 7.84 with these two choices
:::

Two consequences follow. The number of runs grows with the square of the ratio of noise to gain, so halving the gain you want to detect quadruples the runs. And pairing pays exactly when the luck a seed gives both runs is large compared with each run's own luck, as in the sample above: 4 seeds against 48.

Before a large search, measure the noise once: run the baseline with 5 to 10 seeds. Its spread tells you which differences the search can resolve at all and how many seeds the final comparison needs. Among the top configurations, differences smaller than that are ties: break them by cost or simplicity, or with more seeds.` },
      { type: 'check', question: {"type":"mcq","q":"A baseline's accuracy varies by a standard deviation of 0.4 points across seeds. A search reports a configuration that beats it by 0.2 points, with one run each. What should you conclude?","options":["The new configuration is better","Nothing yet: the gap is well within seed noise, so compare them over several paired seeds","The baseline is better","The search was too small"],"answer":1,"explain":"A gap of 0.2 points from one run each is half the run-to-run spread. Several paired seeds, sized with a power calculation, are needed before deciding."} },
      { type: 'text', title: "Model-based search: TPE", md: `Random search ignores everything it has learned. Bayesian optimization uses it: the [Gaussian-process version](#/concept/gaussian-processes) fits a model of the score and proposes the next configuration where an improvement is likely. The **tree-structured Parzen estimator** (TPE; Bergstra, Bardenet, Bengio and Kégl, 2011), Optuna's default sampler, turns the problem around. It splits the trials so far into the best fraction γ and the rest, fits one density to the configurations in each group, and proposes the candidate that is likely under the good density and unlikely under the other:

$$ next x = the candidate with the largest l(x) / g(x) $$
:::where
x — a configuration of hyperparameters
l(x) — a density fitted to the configurations in the best fraction γ of the trials so far, the good ones
g(x) — a density fitted to all the other configurations
γ — "gamma": the fraction of trials counted as good, typically between 10% and 25%
:::

By default TPE builds its densities one hyperparameter at a time, so it handles categorical and conditional choices (a dropout rate only when dropout is switched on) and stays cheap as trials accumulate; a Gaussian process copes better with a few continuous hyperparameters and very few trials. Its first trials (10 in Optuna) are random, to give the densities something to fit. Paired with a pruner that applies successive halving to each trial's intermediate scores, it is a sensible default for most tuning jobs.` },
      { type: 'code', title: "Run locally: an Optuna study with pruning", run: false, md: `Optuna is not available in the in-browser Python. On your own machine (\`pip install optuna scikit-learn\`), this study tunes a small neural network on scikit-learn's handwritten digits: TPE proposes each configuration, every trial reports its validation accuracy after each epoch, and the pruner stops a trial when it falls outside the top third of its rung.`, code: `import numpy as np
import optuna
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = load_digits(return_X_y=True)                    # 1,797 images of 8 x 8 pixels, values 0 to 16
X_train, X_val, y_train, y_val = train_test_split(X / 16.0, y, test_size=0.25, random_state=0)

def objective(trial):
    lr = trial.suggest_float("learning_rate", 1e-4, 1e-1, log=True)
    l2 = trial.suggest_float("l2", 1e-6, 1e-1, log=True)       # scikit-learn calls the L2 penalty alpha
    width = trial.suggest_int("width", 16, 256, log=True)
    batch = trial.suggest_categorical("batch_size", [32, 64, 128])
    model = MLPClassifier(hidden_layer_sizes=(width,), learning_rate_init=lr, alpha=l2,
                          batch_size=batch, random_state=0)   # the same seed for every trial
    for epoch in range(30):
        model.partial_fit(X_train, y_train, classes=np.arange(10))   # one more epoch
        accuracy = model.score(X_val, y_val)
        trial.report(accuracy, step=epoch)                           # an intermediate result for the pruner
        if trial.should_prune():                                     # outside the top third of its rung
            raise optuna.TrialPruned()
    return accuracy

study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=0),
    pruner=optuna.pruners.SuccessiveHalvingPruner(min_resource=1, reduction_factor=3),
)
study.optimize(objective, n_trials=100)
pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
print(f"best accuracy {study.best_value:.3f} with {study.best_params}; {pruned} of 100 trials pruned")
print(optuna.importance.get_param_importances(study))       # which hyperparameters mattered most`, after: `What to look for when you run it:

- Count the pruned trials. Each stopped at the first rung where it fell outside the top third, so the study costs a fraction of 100 × 30 epochs.
- Every trial uses the same seed, so differences between trials come from the hyperparameters rather than from luck. A fair final comparison still re-runs the top few with several seeds.
- \`best_value\` is a selection score, optimistic like every best-of-many result: confirm the winner on a held-out test set before reporting it.
- The importances say which hyperparameters were worth searching, within the ranges searched. Recent versions of Optuna compute them with PED-ANOVA by default; \`FanovaImportanceEvaluator\` gives fANOVA instead.` },
      { type: 'text', title: "Going further: population-based training and hyperparameter importance", md: `- **Population-based training** (PBT; Jaderberg and colleagues, 2017) tunes while training. A population of models trains in parallel; every so often, a weak member copies the weights and hyperparameters of a stronger one (exploit) and then perturbs the hyperparameters, for example multiplying its learning rate by 0.8 or 1.2 (explore). The result is a hyperparameter schedule rather than a single value, found for the compute of one population run. The paper applied it to deep reinforcement learning, machine translation and GANs. The price: a member's history is hard to reproduce on its own, and the population needs many accelerators at once.
- **Hyperparameter importance.** After a study, fit a model from configurations to scores and ask how much of the variation each hyperparameter, or pair of hyperparameters, explains. **fANOVA** (Hutter, Hoos and Leyton-Brown, 2014) does this with a random forest; Optuna's \`get_param_importances\` uses a related method, PED-ANOVA, by default. Usually a few hyperparameters explain most of the variation, which is the observation random search relies on. An importance only holds within the ranges searched: a hyperparameter can look unimportant because its range was too narrow.
- **Other budgets.** Successive halving works with any budget that makes a run cheaper and still predicts the final result: fewer training examples, lower image resolution or a smaller model.
- **Learning-curve extrapolation** predicts where a curve will end from its first epochs, a better basis for stopping runs than the current loss alone.` }
    ],
    when: `- Use random search, or quasi-random search, as the default for exploring several hyperparameters at once; keep grids for one or two.
- Use successive halving or Hyperband (ASHA when trials run on many machines) whenever a short run says something about the final result: fewer epochs, fewer steps or a subset of the data.
- Use TPE or Gaussian-process Bayesian optimization when each trial is expensive and you can afford tens to hundreds of them, especially for a final round that only maximizes the score.
- For neural networks, tune the learning rate first, and re-tune it whenever the batch size, the model size or the schedule changes.
- Run several paired seeds before acting on a small difference, and re-run the winner of any large search with fresh seeds.`,
    pitfalls: `- Searching learning rates or regularization strengths on a linear scale, which puts almost every trial in the top decade of the range.
- Accepting a best value that sits on the edge of the searched range instead of widening the range.
- Comparing two configurations with one seed each, or reporting the best of several seeds as the result.
- Changing the batch size or the model size and keeping the old learning rate.
- Stopping a run early while its learning-rate schedule is still high: the decay that would have improved it never happens.
- An aggressive first rung when early rankings mislead: small learning rates and strong regularization start slowly and are cut before they catch up.
- Choosing anything on the test set, or reporting the best validation score of the search as the final result.`,
    takeaways: [
      'With the same budget, random search tries more distinct values of the hyperparameters that matter; 59 random trials reach the best 5% of a search space with 95% probability.',
      'Successive halving gives many configurations a small budget, keeps the best 1 in η and multiplies the budget by η; Hyperband runs several such brackets to hedge against misleading early rankings.',
      'For neural networks: learning rate first; the batch size is a speed setting, but the learning rate must be re-tuned when it changes; fix the step budget and choose checkpoints afterwards.',
      'Seeds change results: repeat runs, pair the seeds, report the mean and the spread, and size the number of runs with a power calculation.',
      'Once trials are expensive, a model-based sampler such as TPE with a successive-halving pruner, as in Optuna, is a sensible default.'
    ],
    quiz: [
      {"type":"fill","q":"How many independent random trials are needed for a 95% chance that at least one lands in the best 5% of a search space?","answer":["59"],"explain":"n ≥ ln(0.05) / ln(0.95) = 58.4, so 59 trials, close to the often-quoted 60. The answer does not depend on how many hyperparameters there are."},
      {"type":"mcq","q":"A model has 3 hyperparameters and only one of them matters. How many distinct values of that one does a 3 × 3 × 3 grid of 27 trials try?","options":["27","9","3","1"],"answer":2,"explain":"Each hyperparameter takes only 3 values in a 3 × 3 × 3 grid; the other 24 trials repeat them with different values of the two that do not matter. 27 random trials would try 27 values."},
      {"type":"mcq","q":"Successive halving starts 81 configurations at 1 epoch with η = 3. How many configurations reach the rung trained to 27 epochs?","options":["27","9","3","1"],"answer":2,"explain":"81 at 1 epoch, 27 at 3, 9 at 9, 3 at 27 and 1 at 81: each rung keeps a third and triples the budget."},
      {"type":"multi","q":"Which statements about Hyperband are true?","options":["It runs several successive halvings, called brackets, that trade the number of configurations against the starting budget","Its most cautious bracket is random search with every configuration trained in full","It needs a model of the score, such as a Gaussian process","Its brackets cost roughly the same"],"answer":[0,1,3],"explain":"Hyperband samples its configurations at random; BOHB is the variant that adds a model. Running brackets of similar cost hedges against early rankings that mislead."},
      {"type":"order","q":"Put these steps for tuning a new neural network in a sensible order.","items":["Start from a configuration known to work on a similar problem","Sweep the learning rate on a log scale","Add warmup and a decay schedule, and re-tune the peak learning rate","Tune weight decay together with the learning rate","Confirm the best configuration with several seeds"],"explain":"The learning rate matters most and depends on everything else, so it comes first and is re-tuned as other settings change; the winner is confirmed with repeated runs at the end."},
      {"type":"mcq","q":"You double the batch size of a network trained with SGD. What is a reasonable first guess for the new learning rate, before re-tuning it?","options":["Keep it the same","Double it","Halve it","Square it"],"answer":1,"explain":"The linear scaling rule: double the batch, double the rate, usually with a warmup. It is only a starting point, it breaks down for very large batches, and for Adam a square-root rule has been proposed."},
      {"type":"mcq","q":"Two configurations are compared over the same 5 seeds. Why do the per-seed differences give a sharper comparison than the two means?","options":["Runs with the same seed share part of their luck, which cancels in the differences","Pairing doubles the number of runs","Pairing removes the need for a validation set","Pairing makes training deterministic"],"answer":0,"explain":"The same seed gives both runs the same initial weights and batch order. That shared luck moves both scores together, so it drops out of B − A and the standard error shrinks."},
      {"type":"fill","q":"Detecting a gain δ with paired seeds needs about n = 7.84 · s² / δ² runs. With s = 0.4 points and δ = 0.2 points, how many seeds is that, rounded up?","answer":["32"],"explain":"7.84 × 0.4² / 0.2² = 7.84 × 4 = 31.4, so 32 seeds. Halving the gain you want to detect quadruples the number of runs."},
      {"type":"tf","q":"With a cosine learning-rate schedule planned for 10,000 steps, stopping at step 4,000 because the validation loss has not improved for a while gives a fair picture of that configuration.","answer":false,"explain":"At step 4,000 the learning rate is still high, and the decay that often brings large late gains has not happened. The playbook fixes the step budget and picks the best checkpoint afterwards."}
    ],
    problems: [
      {
        id: 'successive-halving', title: 'Successive Halving', difficulty: 'medium',
        prompt: `Implement **successive halving**. \`loss(i, t)\` returns the validation loss of configuration \`i\` after \`t\` epochs (lower is better), and there are \`n\` configurations, numbered 0 to n − 1.

1. Start with every configuration and a budget of \`r0\` epochs.
2. Record the rung as \`(budget, sorted list of the survivors)\`.
3. If only one configuration is left, or the budget has reached \`max_budget\`, return the survivor with the lowest loss at this budget, together with the list of rungs.
4. Otherwise keep the best \`k // eta\` of the \`k\` survivors (at least 1), multiply the budget by \`eta\` without going over \`max_budget\`, and go back to step 2.

Break ties in favour of the smaller configuration number. Nine configurations, with their losses at the budgets that matter:

\`\`\`text
configuration     0      1      2      3      4      5      6      7      8
after 1 epoch     0.650  0.874  0.500  0.800  0.600  0.870  0.788  0.633  0.955
after 3 epochs    0.475  0.707  0.357  0.640  0.400  0.721  0.575  0.529  0.876
after 9 epochs    0.370  0.472  0.289  0.509  0.280  0.550  0.362  0.479  0.705

successive_halving(loss, n=9, eta=3, r0=1, max_budget=9)
->  (2, [(1, [0, 1, 2, 3, 4, 5, 6, 7, 8]), (3, [2, 4, 7]), (9, [2])])
\`\`\`

The first rung keeps 2, 4 and 7, the three lowest after 1 epoch; the second keeps 2, which wins. At 9 epochs configuration 4 would have been slightly better, and configuration 8, the slowest starter, is the best of all after long training: that is the bet successive halving makes.`,
        starter: `
def successive_halving(loss, n, eta, r0, max_budget):
    alive, budget, history = list(range(n)), r0, []
    # TODO: record the rung, then stop or keep the best len(alive) // eta and raise the budget
    return None, history
`,
        solution: `
def successive_halving(loss, n, eta, r0, max_budget):
    alive, budget, history = list(range(n)), r0, []
    while True:
        history.append((budget, sorted(alive)))
        ranked = sorted(alive, key=lambda i: (loss(i, budget), i))      # lowest loss first, ties to the smaller number
        if len(alive) == 1 or budget >= max_budget:
            return ranked[0], history
        alive = ranked[:max(1, len(alive) // eta)]
        budget = min(budget * eta, max_budget)
`,
        hints: ['Sort the survivors by the pair (loss(i, budget), i): the second item breaks ties by the configuration number.', 'Record the rung before deciding whether to stop, so the last rung appears in the history too.', 'The number kept is max(1, len(alive) // eta), and the next budget is min(budget * eta, max_budget).'],
        explain: `Successive halving spends most of its budget on the configurations that look best and only a little on each of the others: here 9 + 3 × 2 + 1 × 6 = 21 epochs instead of 81 to train all nine to 9 epochs. Its one assumption is that early rankings predict final ones. In the example that holds only roughly (configuration 4 overtakes 2 by 9 epochs) and fails for configuration 8, a slow starter. Hyperband runs the same procedure from several starting points to hedge that bet, and Optuna's \`SuccessiveHalvingPruner\` runs an asynchronous version across trials.`,
        tests: [
          { setup: 'FLOOR = [0.30, 0.12, 0.25, 0.40, 0.20, 0.35, 0.15, 0.45, 0.05]\nTAU = [1.0, 6.0, 0.5, 2.0, 1.0, 4.0, 3.0, 0.5, 20.0]\ndef loss(i, t):\n    return FLOOR[i] + (1 - FLOOR[i]) / (1 + t / TAU[i])', call: 'successive_halving(loss, 9, 3, 1, 9)', expect: '(2, [(1, [0, 1, 2, 3, 4, 5, 6, 7, 8]), (3, [2, 4, 7]), (9, [2])])' },
          { name: 'a single configuration', call: 'successive_halving(lambda i, t: 1.0 / t, 1, 3, 1, 27)', expect: '(0, [(1, [0])])' },
          { name: 'eta = 2 keeps half', setup: 'FLOOR = [0.30, 0.12, 0.25, 0.40, 0.20, 0.35, 0.15, 0.45, 0.05]\nTAU = [1.0, 6.0, 0.5, 2.0, 1.0, 4.0, 3.0, 0.5, 20.0]\ndef loss(i, t):\n    return FLOOR[i] + (1 - FLOOR[i]) / (1 + t / TAU[i])', call: 'successive_halving(loss, 9, 2, 1, 8)', expect: '(2, [(1, [0, 1, 2, 3, 4, 5, 6, 7, 8]), (2, [0, 2, 4, 7]), (4, [2, 4]), (8, [2])])' },
          { name: 'ties go to the smaller number', call: 'successive_halving(lambda i, t: 0.5, 6, 3, 2, 18)', expect: '(0, [(2, [0, 1, 2, 3, 4, 5]), (6, [0, 1]), (18, [0])])', hidden: true },
          { name: 'the budget never passes max_budget', call: 'successive_halving(lambda i, t: ((i * 3) % 8) / 8, 8, 3, 2, 10)', expect: '(0, [(2, [0, 1, 2, 3, 4, 5, 6, 7]), (6, [0, 3]), (10, [0])])', hidden: true },
          { name: 'stops at max_budget with several left', call: 'successive_halving(lambda i, t: (i * 5 % 27) / 27 + 1 / t, 27, 3, 1, 9)', expect: '(0, [(1, list(range(27))), (3, [0, 1, 6, 7, 11, 12, 17, 22, 23]), (9, [0, 11, 22])])', hidden: true },
          { name: 'ten configurations', call: 'successive_halving(lambda i, t: (i * 7 % 10) / 10 + 1 / t, 10, 3, 1, 9)', expect: '(0, [(1, list(range(10))), (3, [0, 3, 6]), (9, [0])])', hidden: true },
          { name: 'random learning curves', setup: 'rng = np.random.default_rng(5)\nfloor = rng.uniform(0.1, 0.5, 27)\ntau = 10 ** rng.uniform(-0.5, 1.0, 27)\nloss = lambda i, t: floor[i] + (1 - floor[i]) / (1 + t / tau[i])', call: 'successive_halving(loss, 27, 3, 1, 27)', hidden: true }
        ]
      },
      {
        id: 'random-search-trials', title: 'How Many Random Trials?', difficulty: 'easy',
        prompt: `Each random trial lands in the best fraction \`q\` of a search space with probability q, independently of the other trials. Write \`trials_needed(q, p)\`, the smallest number of trials n for which the chance of at least one trial in that best fraction reaches \`p\`:

$$ 1 − (1 − q)ⁿ ≥ p $$
:::where
q — the fraction of the search space that counts as good, with 0 < q ≤ 1
p — the probability you want of at least one good trial, with 0 < p < 1
n — the number of trials
(1 − q)ⁿ — the chance that all n trials miss the good fraction
:::

\`\`\`text
trials_needed(0.05, 0.95)  ->  59
trials_needed(0.5, 0.75)   ->  2      1 − 0.5² = 0.75 exactly, so 2 trials are enough
\`\`\``,
        starter: `
def trials_needed(q, p):
    # TODO: the smallest n with 1 - (1 - q) ** n >= p
    pass
`,
        solution: `
def trials_needed(q, p):
    n = 0
    while 1 - (1 - q) ** n < p:
        n += 1
    return n
`,
        hints: ['Count n up from 0 until 1 - (1 - q) ** n reaches p.', 'The logarithm gives the same answer in one line, ceil(log(1 - p) / log(1 - q)), but it fails for q = 1 and can be thrown off by rounding when the ratio is a whole number.'],
        explain: `The chance of missing the good fraction with every one of n trials, (1 − q)ⁿ, shrinks geometrically. That is why about 60 random trials find the best 5% with 95% confidence whatever the number of hyperparameters, and why the best 1% costs five times as many (299).`,
        tests: [
          { call: 'trials_needed(0.05, 0.95)', expect: '59' },
          { name: 'exactly on the target', call: 'trials_needed(0.5, 0.75)', expect: '2' },
          { name: 'the best 1%', call: 'trials_needed(0.01, 0.95)', expect: '299' },
          { name: 'the best 10%, 90% sure', call: 'trials_needed(0.1, 0.9)', expect: '22', hidden: true },
          { name: 'every trial is good', call: 'trials_needed(1.0, 0.99)', expect: '1', hidden: true },
          { name: 'the best 2%, 99% sure', call: 'trials_needed(0.02, 0.99)', expect: '228', hidden: true }
        ]
      }
    ],
    refs: [
      { title: 'Bergstra and Bengio, Random Search for Hyper-Parameter Optimization (JMLR, 2012)', url: 'https://jmlr.org/papers/v13/bergstra12a.html' },
      { title: 'Jamieson and Talwalkar, Non-stochastic Best Arm Identification and Hyperparameter Optimization (2016)', url: 'https://arxiv.org/abs/1502.07943', note: 'successive halving' },
      { title: 'Li et al., Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization (JMLR, 2018)', url: 'https://arxiv.org/abs/1603.06560' },
      { title: 'Li et al., A System for Massively Parallel Hyperparameter Tuning (2020)', url: 'https://arxiv.org/abs/1810.05934', note: 'ASHA, asynchronous successive halving' },
      { title: 'Falkner, Klein and Hutter, BOHB: Robust and Efficient Hyperparameter Optimization at Scale (2018)', url: 'https://arxiv.org/abs/1807.01774' },
      { title: 'Godbole, Dahl, Gilmer, Shallue and Nado, Deep Learning Tuning Playbook (Google Research, 2023)', url: 'https://github.com/google-research/tuning_playbook' },
      { title: 'Goyal et al., Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour (2017)', url: 'https://arxiv.org/abs/1706.02677', note: 'the linear scaling rule with warmup' },
      { title: 'Malladi et al., On the SDEs and Scaling Rules for Adaptive Gradient Algorithms (2022)', url: 'https://arxiv.org/abs/2205.10287', note: 'a square-root scaling rule for Adam' },
      { title: 'Yang et al., Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (2022)', url: 'https://arxiv.org/abs/2203.03466', note: 'μP' },
      { title: 'Bouthillier et al., Accounting for Variance in Machine Learning Benchmarks (2021)', url: 'https://arxiv.org/abs/2103.03098' },
      { title: 'Bergstra, Bardenet, Bengio and Kégl, Algorithms for Hyper-Parameter Optimization (NeurIPS, 2011)', url: 'https://papers.nips.cc/paper/4443-algorithms-for-hyper-parameter-optimization', note: 'the tree-structured Parzen estimator' },
      { title: 'Akiba et al., Optuna: A Next-generation Hyperparameter Optimization Framework (2019)', url: 'https://arxiv.org/abs/1907.10902' },
      { title: 'Jaderberg et al., Population Based Training of Neural Networks (2017)', url: 'https://arxiv.org/abs/1711.09846' },
      { title: 'Hutter, Hoos and Leyton-Brown, An Efficient Approach for Assessing Hyperparameter Importance (ICML, 2014)', url: 'https://proceedings.mlr.press/v32/hutter14.html', note: 'fANOVA' },
      { title: 'Melis, Dyer and Blunsom, On the State of the Art of Evaluation in Neural Language Models (2018)', url: 'https://arxiv.org/abs/1707.05589' }
    ]
  }
  ]);
})(typeof globalThis !== 'undefined' ? globalThis : window);
