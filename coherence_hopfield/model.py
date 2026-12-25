"""Network and per-step input of each model.

Notation (as in the README)
---------------------------
N        number of binary neurons, s_j in {0, 1}
xi       P x N patterns; each neuron belongs to each pattern with probability f
W        covariance Hebbian weights, W_ij = kappa / (N f (1-f)) * sum_mu (xi_i - f)(xi_j - f), W_ii = 0
W+, W-   positive and negative parts of W, W = W+ - W-   (both >= 0)

Models
------
standard       I_i = sum_j W_ij s_j
higher-order   I_i = (R_i - 1) / g,   R_i = prod_j (1 + g W+_ij s_j) / prod_k (1 + g W-_ik s_k)
               Excitatory coincidences multiply in the numerator; inhibitory inputs divide.
               As g -> 0 this tends to the standard model.
single order   the term of one order only in the expansion of (R_i - 1)/g in powers of g
               (order n = n-1 presynaptic factors; order 2 is the standard model).

All models use the same pairwise weights W: no model here stores more parameters than the standard one.
"""
from dataclasses import dataclass, field
from math import comb

import numpy as np

F_DEFAULT = 0.1          # sparseness: probability that a neuron belongs to a pattern
EXP_CLIP = 50.0          # log R is clipped at this value to avoid overflow in exp()


@dataclass
class Network:
    xi: np.ndarray                    # P x N boolean patterns
    W: np.ndarray                     # N x N weights (float32), zero diagonal
    Wp: np.ndarray                    # max(W, 0)
    Wm: np.ndarray                    # max(-W, 0)
    kappa: float                      # weight scale
    f: float                          # sparseness
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def N(self):
        return self.W.shape[0]

    @property
    def P(self):
        return self.xi.shape[0]

    def member_weight(self):
        """Weight between two neurons that share exactly one pattern and nothing else: kappa (1-f) / (N f)."""
        return self.kappa * (1 - self.f) / (self.N * self.f)

    def mean_members(self):
        """Mean number of *other* members of a pattern, N f - 1 (79 for N = 800, f = 0.1)."""
        return int(round(self.N * self.f)) - 1


def build_network(N, P, rng, kappa=1.0, f=F_DEFAULT):
    """Random sparse patterns and covariance Hebbian weights.

    The threshold of the neurons is never rescaled together with kappa: kappa is a real change of
    the recurrent weights relative to threshold and noise.
    """
    xi = rng.random((P, N)) < f
    X = (xi - f).astype(np.float32)
    W = np.float32(kappa) * (X.T @ X) / np.float32(N * f * (1 - f))
    np.fill_diagonal(W, 0)
    return Network(xi=xi, W=W, Wp=np.maximum(W, 0), Wm=np.maximum(-W, 0), kappa=float(kappa), f=f)


# ----------------------------------------------------------------------------------------------
# standard (pairwise) model
# ----------------------------------------------------------------------------------------------
def standard_input(net, s):
    """I = W s.  Simulated directly, not as a limit of the higher-order model."""
    return net.W @ s


# ----------------------------------------------------------------------------------------------
# higher-order model
# ----------------------------------------------------------------------------------------------
def _log_factors(net, g):
    """log(1 + g W+) and log(1 + g W-), cached per g.  For binary s, log R = L+ s - L- s."""
    key = ('log', float(g))
    if key not in net._cache:
        net._cache[key] = (np.log1p(g * net.Wp), np.log1p(g * net.Wm))
    return net._cache[key]


def higher_order_input(net, s, g):
    """I = (R - 1) / g  with  R = prod(1 + g W+ s) / prod(1 + g W- s).

    Expansion in g:
        I = W s + g [ sum_{j<l} W+ W+ s s  -  (W+ s)(W- s)  +  sum_{k<=m} W- W- s s ] + O(g^2)
    so the model is the pairwise model plus higher-order terms.  Things to keep in mind:
      * excitation x inhibition enters with a negative sign (inhibition pulls the product down);
      * inhibition x inhibition enters with a positive sign (division saturates);
      * a single inhibitory input has effective weight W- / (1 + g W-).
    """
    Lp, Lm = _log_factors(net, g)
    logR = np.minimum(Lp @ s - Lm @ s, EXP_CLIP)
    return (np.exp(logR) - 1.0) / g


# ----------------------------------------------------------------------------------------------
# a single order of the higher-order model
# ----------------------------------------------------------------------------------------------
def _weight_powers(net, mmax):
    """Elementwise powers (W+)^r and (W-)^r for r = 1..mmax, cached."""
    key = ('pow', mmax)
    if key not in net._cache:
        net._cache[key] = ([None] + [net.Wp ** r for r in range(1, mmax + 1)],
                           [None] + [net.Wm ** r for r in range(1, mmax + 1)])
    return net._cache[key]


def order_coefficients(net, s, mmax):
    """Coefficients c_0 .. c_mmax of  R = sum_m g^m c_m  for a binary state s.

    c_m = sum_{p+q=m} (-1)^q e_p(W+ s) h_q(W- s), with e_p the elementary symmetric polynomial of the
    active excitatory inputs (products of p different inputs) and h_q the complete homogeneous
    polynomial of the active inhibitory inputs.  Computed without enumerating tuples:

        log R = sum_r g^r t_r,     t_r = (-1)^(r+1) [ (W+)^r s - (W-)^r s ] / r     (elementwise powers)
        m c_m = sum_{r=1..m} r t_r c_(m-r),   c_0 = 1.

    c_1 = W s is the standard model.
    """
    WpP, WmP = _weight_powers(net, mmax)
    t = [None] + [((-1) ** (r + 1)) * (WpP[r] @ s - WmP[r] @ s) / r for r in range(1, mmax + 1)]
    c = [np.ones_like(t[1])]
    for m in range(1, mmax + 1):
        c.append(sum(r * t[r] * c[m - r] for r in range(1, m + 1)) / m)
    return c


def single_order_scale(net, order, signal):
    """Gain G_n such that a member receives `signal` per step when the other N f - 1 members of an
    isolated pattern fire together:  G_n = signal / ( C(N f - 1, n-1) * w^(n-1) )."""
    m = order - 1
    return signal / (comb(net.mean_members(), m) * net.member_weight() ** m)


def single_order_input(net, s, order, signal):
    """Only the order-n term of the higher-order model:  I = G_n c_(n-1).

    With a single order, kappa and the gain are redundant, so the only free parameter is `signal`.
    order = 2 with signal = kappa (1-f) (N f - 1)/(N f) is exactly the standard model.
    """
    m = order - 1
    return single_order_scale(net, order, signal) * order_coefficients(net, s, m)[m]


# ----------------------------------------------------------------------------------------------
# controls (not the model; they test what the division by inhibition does)
# ----------------------------------------------------------------------------------------------
def control_excitation_only(net, s, g):
    """Pairwise model + excitatory higher-order terms, inhibition NOT entering the higher-order part:
        I = W s + [ (prod(1 + g W+ s) - 1)/g - W+ s ]
    """
    Lp, _ = _log_factors(net, g)
    return net.W @ s + (np.exp(np.minimum(Lp @ s, EXP_CLIP)) - 1.0) / g - net.Wp @ s


def control_form_a(net, s, g):
    """Pairwise model + excitatory higher-order terms divided by the inhibitory product ("form A"):
        I = W s + [ (prod(1 + g W+ s) - 1)/g - W+ s ] / prod(1 + g W- s)
    Here the higher-order part is never negative.
    """
    Lp, Lm = _log_factors(net, g)
    extra = (np.exp(np.minimum(Lp @ s, EXP_CLIP)) - 1.0) / g - net.Wp @ s
    return net.W @ s + extra * np.exp(-np.minimum(Lm @ s, EXP_CLIP))
