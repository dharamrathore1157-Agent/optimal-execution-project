"""
almgren_chriss.py

Implementation of the Almgren-Chriss (2000) optimal execution model:
"Optimal Execution of Portfolio Transactions"

The problem: you need to sell (or buy) a large quantity X of a stock over
a fixed time horizon T. Selling too fast moves the price against you
(market impact cost). Selling too slow exposes you to price volatility
risk during the execution window (timing risk).

Almgren-Chriss finds the trading trajectory that minimizes a combination
of expected execution cost and the variance of that cost, parameterized
by a risk-aversion coefficient lambda.

Key model components:
- Permanent impact: price moves permanently due to trading (information leakage)
- Temporary impact: price moves temporarily due to liquidity consumption,
  reverts after each trade
- The optimal trajectory is a smooth function of risk aversion: high risk
  aversion -> trade fast (front-loaded), low risk aversion -> trade slowly (TWAP-like)
"""

import numpy as np


class AlmgrenChrissModel:
    def __init__(self, X, T, N, sigma, eta, gamma, lam, epsilon=0.0):
        """
        X       : total shares to execute (e.g. 100_000)
        T       : time horizon in days (e.g. 1.0 for one trading day)
        N       : number of discrete trading intervals
        sigma   : daily volatility of the stock (e.g. 0.02 = 2%)
        eta     : temporary impact coefficient (cost per share traded per unit rate)
        gamma   : permanent impact coefficient (price drift per share traded)
        lam     : risk-aversion parameter (lambda). Higher = more risk averse
                  = trade faster to reduce variance, at the cost of higher
                  expected impact cost.
        epsilon : fixed cost per trade (e.g. bid-ask spread / 2), optional
        """
        self.X = X
        self.T = T
        self.N = N
        self.tau = T / N
        self.sigma = sigma
        self.eta = eta
        self.gamma = gamma
        self.lam = lam
        self.epsilon = epsilon

    def optimal_trajectory(self):
        """
        Returns the optimal holdings trajectory x_k (shares remaining to sell)
        at each time step k = 0..N, following the closed-form Almgren-Chriss
        solution (using a hyperbolic-sine trajectory).
        """
        eta_tilde = self.eta - 0.5 * self.gamma * self.tau
        kappa_tilde_sq = (self.lam * self.sigma ** 2) / max(eta_tilde, 1e-12)
        kappa = np.arccosh(1 + 0.5 * kappa_tilde_sq * self.tau ** 2) / self.tau \
            if (1 + 0.5 * kappa_tilde_sq * self.tau ** 2) >= 1 else 1e-6

        t = np.linspace(0, self.T, self.N + 1)
        if kappa * self.T < 1e-6:
            # risk aversion ~ 0 -> degenerates to linear (TWAP) trajectory
            x = self.X * (1 - t / self.T)
        else:
            x = self.X * np.sinh(kappa * (self.T - t)) / np.sinh(kappa * self.T)
        return x

    def trade_schedule(self):
        """Returns the number of shares to sell in each interval (n_k)."""
        x = self.optimal_trajectory()
        n = -np.diff(x)  # shares sold each interval
        return n, x

    def expected_cost_and_variance(self):
        """
        Computes the expected implementation shortfall cost and its variance
        for the optimal trajectory, per the Almgren-Chriss closed-form formulas.
        """
        n, x = self.trade_schedule()
        # Expected cost: permanent impact (linear) + temporary impact (per trade)
        expected_cost = 0.5 * self.gamma * self.X ** 2 + \
            self.eta * np.sum(n ** 2) / self.tau
        # Variance of cost, from residual holdings exposed to volatility
        variance_cost = self.sigma ** 2 * np.sum(x[:-1] ** 2 * self.tau)
        return expected_cost, variance_cost


def twap_schedule(X, T, N):
    """Time-Weighted Average Price: sell equal amounts each interval."""
    t = np.linspace(0, T, N + 1)
    x = X * (1 - t / T)
    n = -np.diff(x)
    return n, x


def immediate_schedule(X, T, N):
    """Sell everything in the first interval (fastest possible execution)."""
    x = np.zeros(N + 1)
    x[0] = X
    n = -np.diff(x)
    return n, x


if __name__ == "__main__":
    model = AlmgrenChrissModel(
        X=100_000, T=1.0, N=20, sigma=0.02, eta=2.5e-6, gamma=2.5e-7, lam=2e-6
    )
    n, x = model.trade_schedule()
    cost, var = model.expected_cost_and_variance()
    print("Optimal trade schedule (shares per interval):")
    print(np.round(n, 0))
    print(f"\nExpected cost: ${cost:,.2f}")
    print(f"Cost std dev:  ${np.sqrt(var):,.2f}")
