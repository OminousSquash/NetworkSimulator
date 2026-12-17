import numpy as np


class FundamentalPrice:
    """Shared mid-price in ticks, used by every venue.

    The whole path up to `horizon` is generated when the object is created,
    and `mid_at(t)` looks it up. Reading never changes the path, so a venue
    whose generator has run ahead cannot move the mid forward for another
    venue (the earlier version had this lookahead bug).

    The path is a compound Poisson process: steps at exponential gaps with
    calibrated sizes. Real venues share a fundamental price, so arbitrage gaps
    come from order flow and link delays, not from two independent walks.
    """

    def __init__(self, start_mid, step_rate, step_values, step_probs, rng, horizon):
        if horizon <= 0:
            raise ValueError(f"horizon must be positive, got {horizon}")
        step_values = np.asarray(step_values, dtype=float)
        step_probs = np.asarray(step_probs, dtype=float)

        # Same draw order as before (gap, step, gap, step, ...), so a given
        # seed produces the same path as the old lazily advanced version.
        times = [0.0]
        mids = [float(start_mid)]
        if step_rate > 0:
            t = rng.exponential(1.0 / step_rate)
            while t <= horizon:
                mids.append(mids[-1] + rng.choice(step_values, p=step_probs))
                times.append(t)
                t += rng.exponential(1.0 / step_rate)

        self.horizon = float(horizon)
        self.times = np.asarray(times)  # times[0] = 0; times[i] = when step i happened
        self.mids = np.asarray(mids)    # mids[i] = mid from times[i] until times[i + 1]

    def mid_at(self, t: float) -> float:
        """Mid price in force at time t (after any step exactly at t)."""
        if t < 0:
            raise ValueError(f"no mid before time 0, asked for {t}")
        i = int(np.searchsorted(self.times, t, side="right")) - 1
        return float(self.mids[i])

    def advance(self, t: float) -> float:
        """Old name for mid_at, kept so existing callers still work."""
        return self.mid_at(t)

    @classmethod
    def from_params(cls, mid_params, start_mid, rng, horizon):
        return cls(start_mid=start_mid,
                   step_rate=mid_params["rate"],
                   step_values=mid_params["step_values"],
                   step_probs=mid_params["step_probs"],
                   rng=rng,
                   horizon=horizon)
