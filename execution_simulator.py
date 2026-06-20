"""
execution_simulator.py

Simulates executing a given trade schedule against a stochastic price path,
applying both temporary and permanent market impact, so we can compare
realized implementation shortfall across strategies (Almgren-Chriss optimal,
TWAP, VWAP-like, immediate) rather than relying purely on closed-form
formulas.

Implementation shortfall = difference between the price you actually got
and the "arrival price" (price when you decided to start trading), in
dollars, including market impact.
"""

import numpy as np


def simulate_price_path(S0, sigma, T, N, seed=None):
    """Simulates a GBM-like price path with N steps over horizon T (days)."""
    rng = np.random.default_rng(seed)
    dt = T / N
    shocks = rng.normal(0, sigma * np.sqrt(dt), N)
    prices = S0 * np.exp(np.cumsum(shocks) - 0.5 * sigma ** 2 * dt * np.arange(1, N + 1))
    return np.concatenate([[S0], prices])


def execute_schedule(n_shares, price_path, eta, gamma, tau, epsilon=0.0):
    """
    Executes a trade schedule (n_shares: shares sold each interval) against
    a given price path, applying:
      - permanent impact: shifts the "fundamental" price path going forward
      - temporary impact: extra slippage on the executed price for that interval,
        which reverts (doesn't carry to next interval's reference price)
      - epsilon: fixed cost per share traded (captures bid-ask spread)

    Returns realized average execution price and total implementation
    shortfall in dollars vs. the arrival price (price_path[0]).
    """
    S0 = price_path[0]
    N = len(n_shares)
    cash_received = 0.0
    cumulative_permanent_shift = 0.0

    for k in range(N):
        base_price = price_path[k] - cumulative_permanent_shift
        trade_rate = n_shares[k] / tau
        temp_impact = eta * trade_rate
        exec_price = base_price - temp_impact - epsilon
        cash_received += exec_price * n_shares[k]

        # permanent impact accumulates and persists for subsequent trades
        cumulative_permanent_shift += gamma * n_shares[k]

    total_shares = n_shares.sum()
    avg_exec_price = cash_received / total_shares if total_shares > 0 else np.nan
    implementation_shortfall = (S0 - avg_exec_price) * total_shares
    return avg_exec_price, implementation_shortfall


def compare_strategies(X, T, N, sigma, eta, gamma, lam, S0=100.0,
                        n_simulations=500, seed=42):
    """
    Runs Almgren-Chriss optimal, TWAP, and immediate-execution strategies
    across many simulated price paths, and returns realized implementation
    shortfall distributions for each, so we can compare not just the
    expected cost but the actual risk (variance) of each approach.
    """
    from almgren_chriss import AlmgrenChrissModel, twap_schedule, immediate_schedule

    ac_model = AlmgrenChrissModel(X, T, N, sigma, eta, gamma, lam)
    n_ac, _ = ac_model.trade_schedule()
    n_twap, _ = twap_schedule(X, T, N)
    n_immediate, _ = immediate_schedule(X, T, N)

    tau = T / N
    rng = np.random.default_rng(seed)

    results = {"almgren_chriss": [], "twap": [], "immediate": []}

    for i in range(n_simulations):
        sim_seed = int(rng.integers(0, 1_000_000))
        path = simulate_price_path(S0, sigma, T, N, seed=sim_seed)

        for name, schedule in [("almgren_chriss", n_ac),
                                ("twap", n_twap),
                                ("immediate", n_immediate)]:
            _, shortfall = execute_schedule(schedule, path, eta, gamma, tau)
            results[name].append(shortfall)

    return {k: np.array(v) for k, v in results.items()}


if __name__ == "__main__":
    results = compare_strategies(
        X=100_000, T=1.0, N=20, sigma=0.02, eta=2.5e-6, gamma=2.5e-7,
        lam=2e-6, n_simulations=500
    )
    for name, shortfalls in results.items():
        print(f"{name:15s}  mean shortfall: ${shortfalls.mean():>10,.0f}   "
              f"std: ${shortfalls.std():>10,.0f}")
