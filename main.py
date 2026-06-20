"""
main.py
Runs the full optimal execution analysis:
  1. Computes the Almgren-Chriss optimal trade trajectory for a large order
  2. Compares it against TWAP and immediate (naive) execution strategies
     by simulating each against hundreds of stochastic price paths with
     realistic market impact
  3. Plots the trade trajectories, the realized cost distributions, and
     the cost-vs-risk EFFICIENT FRONTIER as risk aversion (lambda) varies
     -- this is the actual output a trading desk uses to choose how
     aggressively to execute an order.

Usage:
    python main.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from almgren_chriss import AlmgrenChrissModel, twap_schedule, immediate_schedule
from execution_simulator import compare_strategies

# ---- Order / market parameters (illustrative, tune freely) ----
X = 100_000          # shares to sell
T = 1.0               # 1 trading day horizon
N = 20                # 20 discrete trading intervals (e.g. every ~20 min)
SIGMA = 0.02          # 2% daily volatility
ETA = 2.5e-6          # temporary impact coefficient
GAMMA = 2.5e-7        # permanent impact coefficient
LAM = 0.02            # risk-aversion parameter for the "headline" comparison
S0 = 100.0
N_SIMS = 1000

OUT_DIR = "outputs"


def plot_trajectories():
    ac_model = AlmgrenChrissModel(X, T, N, SIGMA, ETA, GAMMA, LAM)
    _, x_ac = ac_model.trade_schedule()
    _, x_twap = twap_schedule(X, T, N)
    _, x_immediate = immediate_schedule(X, T, N)

    t = np.linspace(0, T, N + 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, x_ac, label="Almgren-Chriss (optimal)", linewidth=2)
    ax.plot(t, x_twap, label="TWAP (naive, linear)", linestyle="--")
    ax.plot(t, x_immediate, label="Immediate (dump all at once)", linestyle=":")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Shares remaining to execute")
    ax.set_title(f"Optimal Execution Trajectories (X={X:,} shares, lambda={LAM})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/trajectories.png", dpi=150)
    plt.close(fig)


def plot_cost_distributions():
    results = compare_strategies(X, T, N, SIGMA, ETA, GAMMA, LAM, S0, N_SIMS)

    fig, ax = plt.subplots(figsize=(9, 5))
    for name, shortfalls in results.items():
        ax.hist(shortfalls, bins=40, alpha=0.55, label=name)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Implementation Shortfall ($)")
    ax.set_title(f"Realized Execution Cost Distribution Across {N_SIMS} Simulated Markets")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/cost_distributions.png", dpi=150)
    plt.close(fig)

    summary = {name: (s.mean(), s.std()) for name, s in results.items()}
    return summary


def plot_efficient_frontier():
    """
    The classic Almgren-Chriss output: as risk aversion (lambda) increases,
    expected cost goes up but variance (risk) goes down. This traces out
    the efficient frontier a trading desk uses to pick an execution speed
    appropriate for their risk tolerance.
    """
    lambdas = np.logspace(-5, 0, 25)
    costs, stds = [], []
    for lam in lambdas:
        model = AlmgrenChrissModel(X, T, N, SIGMA, ETA, GAMMA, lam)
        cost, var = model.expected_cost_and_variance()
        costs.append(cost)
        stds.append(np.sqrt(var))

    fig, ax = plt.subplots(figsize=(9, 5))
    sc = ax.scatter(stds, costs, c=np.log10(lambdas), cmap="viridis")
    ax.plot(stds, costs, alpha=0.3, color="gray")
    ax.set_xlabel("Cost Std Dev ($) -- Risk")
    ax.set_ylabel("Expected Execution Cost ($)")
    ax.set_title("Almgren-Chriss Efficient Frontier: Cost vs. Risk Tradeoff")
    cbar = fig.colorbar(sc)
    cbar.set_label("log10(risk aversion lambda)")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/efficient_frontier.png", dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=== 1. Computing optimal trade trajectory ===")
    plot_trajectories()
    print(f"Saved {OUT_DIR}/trajectories.png")

    print("\n=== 2. Simulating realized execution cost across price paths ===")
    summary = plot_cost_distributions()
    for name, (mean, std) in summary.items():
        print(f"{name:15s}  mean shortfall: ${mean:>10,.0f}   std: ${std:>10,.0f}")
    print(f"Saved {OUT_DIR}/cost_distributions.png")

    print("\n=== 3. Tracing the efficient frontier (cost vs risk) ===")
    plot_efficient_frontier()
    print(f"Saved {OUT_DIR}/efficient_frontier.png")

    # save summary CSV
    import pandas as pd
    pd.DataFrame(summary, index=["mean_shortfall", "std_shortfall"]).T.to_csv(
        f"{OUT_DIR}/strategy_comparison.csv"
    )
    print(f"\nSaved {OUT_DIR}/strategy_comparison.csv")
    print(f"\nAll outputs saved to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
