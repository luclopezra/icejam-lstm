"""
GEV distribution of the ice-jam event discharges.
References
----------
Hosking, J.R.M., Wallis, J.R., Wood, E.F. (1985). Estimation of the
    generalized extreme-value distribution by the method of
    probability-weighted moments. Technometrics 27(3), 251-261.
    doi:10.1080/00401706.1985.10488049
Hosking, J.R.M. (1990). L-moments: analysis and estimation of
    distributions using linear combinations of order statistics. JRSS-B
    52(1), 105-124. doi:10.1111/j.2517-6161.1990.tb01775.x
Coles, S. (2001). An Introduction to Statistical Modeling of Extreme
    Values. Springer. doi:10.1007/978-1-4471-3675-0
Gringorten, I.I. (1963). A plotting rule for extreme probability paper.
    J. Geophys. Res. 68(3), 813-814. doi:10.1029/JZ068i003p00813
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gamma, log

import numpy as np
from scipy import stats


@dataclass
class GEVParams:
    xi: float      # Coles shape (xi > 0 heavy tail)
    loc: float
    scale: float
    method: str

    @property
    def scipy_c(self) -> float:
        return -self.xi

    def rvs(self, size, rng):
        return stats.genextreme.rvs(c=self.scipy_c, loc=self.loc,
                                    scale=self.scale, size=size,
                                    random_state=rng)

    def exceedance(self, q):
        return stats.genextreme.sf(q, c=self.scipy_c, loc=self.loc,
                                   scale=self.scale)

    def quantile_from_exceedance(self, p):
        return stats.genextreme.isf(p, c=self.scipy_c, loc=self.loc,
                                    scale=self.scale)

    def cdf(self, q):
        return stats.genextreme.cdf(q, c=self.scipy_c, loc=self.loc,
                                    scale=self.scale)


def sample_lmoments(x) -> tuple[float, float, float]:
    """Unbiased sample L-moments l1, l2 and L-skewness t3 (Hosking, 1990)."""
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    # float ranks: integer (j-1)(j-2) overflows int32 (numpy < 2 on Windows) for n > ~46,000
    j = np.arange(1, n + 1, dtype=float)
    b0 = x.mean()
    b1 = np.sum((j - 1) / (n - 1) * x) / n
    b2 = np.sum((j - 1) * (j - 2) / ((n - 1) * (n - 2)) * x) / n
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    return l1, l2, l3 / l2


def fit_gev_lmoments(x) -> GEVParams:
    """GEV by L-moments; k from Hosking et al. (1985), eq. 14 approximation."""
    l1, l2, t3 = sample_lmoments(x)
    c = 2.0 / (3.0 + t3) - log(2.0) / log(3.0)
    k = 7.8590 * c + 2.9554 * c * c
    scale = l2 * k / ((1 - 2.0 ** (-k)) * gamma(1 + k))
    loc = l1 - scale * (1 - gamma(1 + k)) / k
    return GEVParams(xi=-k, loc=loc, scale=scale, method="L-moments")


def gringorten(n: int) -> np.ndarray:
    """Exceedance plotting positions (i - 0.44)/(n + 0.12), i = 1..n (descending)."""
    i = np.arange(1, n + 1)
    return (i - 0.44) / (n + 0.12)
