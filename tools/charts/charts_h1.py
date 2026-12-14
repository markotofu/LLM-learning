"""Chart data for batch H1: the hyperparameter-tuning lesson (why random search beats a grid on a budget).

1. The chance that n random trials include at least one in the best 5% of the search space: 1 - 0.95**n.
2. Two hyperparameters, only one of which matters. A grid of k x k trials tries k values of the one that matters;
   random search with the same k*k trials tries k*k values. For each budget the best value of the important
   hyperparameter is placed uniformly at random in [0, 1] (2000 times), and we measure how far the closest value
   tried is from it. The grid is centred ((i + 0.5) / k), its most favourable layout.

Usage, from anywhere: python tools/charts/charts_h1.py <output patch>   (needs numpy)"""
import json, sys

import numpy as np

out = []
def chart(concept, where, title, spec, md="", after=""):
    pos = " ".join(f'{k}="{v}"' for k, v in where.items())
    block = [f"### INSERT concept={concept} {pos}", f"@@ chart | {title}"] + ([md] if md else []) + ["%% spec", json.dumps(spec, ensure_ascii=False)]
    if after: block += ["%% after", after]
    out.append("\n".join(block))

# ---- 1. at least one of n random trials in the best 5%
ns = [1, 2, 5, 10, 20, 30, 45, 60, 90, 120]
hit = [round(1 - 0.95 ** n, 3) for n in ns]
chart("hyperparameter-tuning", {"after": "Random search beats a grid on a budget"}, "The chance that n random trials reach the best 5%",
      {"kind": "line", "x": ns, "series": [{"name": "at least one trial in the best 5%", "y": hit}],
       "xLabel": "number of random trials", "yLabel": "probability", "yMin": 0, "yMax": 1, "hlines": [{"y": 0.95, "label": "95%"}]},
      md="1 − 0.95ⁿ for budgets from 1 to 120 trials:",
      after=f"The chance climbs fast and then flattens: 10 trials give {hit[3]:.0%}, 20 give {hit[4]:.0%}, 60 give {hit[7]:.1%}, and doubling to 120 adds less than 5 points. "
            "The curve does not depend on how many hyperparameters there are, only on the fraction that counts as good. Aiming for the best 1% instead needs 299 trials for the same 95%.")

# ---- 2. distance from the best value of the one hyperparameter that matters
rng = np.random.default_rng(0)
budgets = [4, 9, 16, 25, 36, 49, 64, 81, 100]
grid_gap, rand_gap = [], []
for b in budgets:
    k = int(round(b ** 0.5))
    grid = (np.arange(k) + 0.5) / k
    best = rng.uniform(size=2000)
    grid_gap.append(round(float(np.abs(best[:, None] - grid[None, :]).min(axis=1).mean()), 4))
    tries = rng.uniform(size=(2000, b))
    rand_gap.append(round(float(np.abs(best[:, None] - tries).min(axis=1).mean()), 4))
chart("hyperparameter-tuning", {"after": "Grid against random when one hyperparameter matters"}, "How close each search gets to the best value",
      {"kind": "line", "x": budgets, "series": [{"name": "grid (k × k trials)", "y": grid_gap}, {"name": "random search", "y": rand_gap}],
       "xLabel": "number of trials", "yLabel": "distance from the best value (log scale)", "yLog": True},
      md="The same effect in general. One hyperparameter matters, its best value sits at a random point between 0 and 1, and each search gets k × k trials: "
         "a grid tries k values of it (each in the middle of one of k equal cells, the grid's most favourable layout), random search tries k × k. "
         "The chart shows the average distance from the best value to the closest value tried, over 2,000 random problems per budget:",
      after=f"With 4 trials the two are level ({grid_gap[0]:.3f} against {rand_gap[0]:.3f}). After that the grid improves like 1 / k and random search like 1 / (k × k): "
            f"at 100 trials the grid is still {grid_gap[-1]:.3f} away on average, {grid_gap[-1] / rand_gap[-1]:.0f} times further than random search ({rand_gap[-1]:.3f}). "
            "Every extra unimportant hyperparameter makes this worse for the grid: with three hyperparameters, 100 trials give a grid fewer than 5 values of each.")

with open(sys.argv[1], "w", encoding="utf-8") as f:
    f.write("\n\n".join(out) + "\n")
print(f"wrote {len(out)} charts to {sys.argv[1]}")
