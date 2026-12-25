"""Network construction and the per-step input of each model.

Notation (same as in the README)
--------------------------------
N        number of binary neurons; the state of neuron j is s_j in {0, 1}
xi       P x N patterns; each neuron belongs to each pattern with probability f
W        covariance Hebbian weights,
             W_ij = kappa / (N f (1-f)) * sum_mu (xi_i^mu - f)(xi_j^mu - f),   W_ii = 0
W+, W-   positive and negative parts of W, both >= 0, with W = W+ - W-

Models (they differ ONLY in how the input I_i of one time step is computed)
----------------------------------------------------------------------------
standard       I_i = sum_j W_ij s_j
higher-order   I_i = (R_i - 1) / g,
               R_i = prod_j (1 + g W+_ij s_j) / prod_k (1 + g W-_ik s_k)
               Coincident excitatory inputs multiply in the numerator; inhibitory inputs divide.
               As g -> 0 this tends to the standard model.
single order   one term only of the expansion of (R_i - 1)/g in powers of g
               (order n uses n-1 presynaptic factors; order 2 is the standard model).

Every model uses the same pairwise weights W, so none of them stores more parameters than the
standard model.
"""
from dataclasses import dataclass, field
from math import comb

import numpy as np

# Sparseness: probability that a given neuron belongs to a given pattern.
F_DEFAULT = 0.1
# Upper bound applied to log R before exponentiating, so that exp() cannot overflow.
EXP_CLIP = 50.0


@dataclass
class Network:
    """Everything that defines one stored network."""
    xi: np.ndarray        # P x N boolean array; xi[mu, i] is True if neuron i belongs to pattern mu
    W: np.ndarray         # N x N float32 weight matrix with zero diagonal
    Wp: np.ndarray        # excitatory part, max(W, 0)
    Wm: np.ndarray        # inhibitory part, max(-W, 0)  (stored as non-negative numbers)
    kappa: float          # overall weight scale used when W was built
    f: float              # sparseness used when the patterns were drawn
    # Private cache for matrices that are expensive to recompute (logs and powers of W+ and W-).
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def N(self):
        """Number of neurons."""
        return self.W.shape[0]

    @property
    def P(self):
        """Number of stored patterns."""
        return self.xi.shape[0]

    def member_weight(self):
        """Weight w between two neurons that share exactly one pattern (and nothing else).

        From the Hebbian rule: (1-f)(1-f) * kappa / (N f (1-f)) = kappa (1-f) / (N f).
        """
        return self.kappa * (1 - self.f) / (self.N * self.f)

    def mean_members(self):
        """Mean number of OTHER members of a pattern, N f - 1 (79 for N = 800, f = 0.1)."""
        return int(round(self.N * self.f)) - 1


def build_network(N, P, rng, kappa=1.0, f=F_DEFAULT):
    """Draw P random sparse patterns and store them with the covariance Hebbian rule.

    Parameters
    ----------
    N, P   number of neurons and of patterns
    rng    numpy random Generator (controls the patterns)
    kappa  overall weight scale.  The firing threshold is NEVER rescaled together with kappa,
           so changing kappa really changes the weights relative to threshold and noise.
    f      sparseness

    Returns
    -------
    Network
    """
    # Each neuron joins each pattern independently with probability f.
    xi = rng.random((P, N)) < f
    # Mean-subtracted patterns (xi - f), as required by the covariance rule.
    X = (xi - f).astype(np.float32)
    # Sum over patterns of the outer products (xi_i - f)(xi_j - f), with the normalisation
    # kappa / (N f (1-f)).  X.T @ X computes all outer products at once.
    W = np.float32(kappa) * (X.T @ X) / np.float32(N * f * (1 - f))
    # No self-connections.
    np.fill_diagonal(W, 0)
    # Split into excitatory and inhibitory parts; both are stored as non-negative matrices.
    return Network(xi=xi, W=W, Wp=np.maximum(W, 0), Wm=np.maximum(-W, 0), kappa=float(kappa), f=f)


# ----------------------------------------------------------------------------------------------
# Standard (pairwise) model
# ----------------------------------------------------------------------------------------------
def standard_input(net, s):
    """Input of the standard model, I = W s.

    s has shape (N, trials): one column per independent trial.
    The standard model is simulated directly; it is not obtained as a limit of the higher-order
    model.
    """
    return net.W @ s


# ----------------------------------------------------------------------------------------------
# Higher-order model
# ----------------------------------------------------------------------------------------------
def _log_factors(net, g):
    """Return the matrices log(1 + g W+) and log(1 + g W-), computing them once per value of g.

    Because s_j is 0 or 1, the product over active inputs becomes a sum of logs:
        log prod_j (1 + g W+_ij s_j) = sum_j log(1 + g W+_ij) s_j .
    This turns the products of the model into two matrix-vector multiplications.
    """
    key = ('log', float(g))                 # cache key: one entry per gain g
    if key not in net._cache:               # compute only the first time this g is used
        net._cache[key] = (np.log1p(g * net.Wp), np.log1p(g * net.Wm))
    return net._cache[key]


def higher_order_input(net, s, g):
    """Input of the higher-order model, I = (R - 1) / g.

        R_i = prod_j (1 + g W+_ij s_j) / prod_k (1 + g W-_ik s_k)

    Expanding in g:
        I_i = sum_j W_ij s_j + g (A_i - B_i + C_i) + O(g^2)
        A_i = sum_{j<l}  W+_ij W+_il s_j s_l          excitation x excitation (coincidences)
        B_i = (sum_j W+_ij s_j)(sum_k W-_ik s_k)      excitation x inhibition (negative sign)
        C_i = sum_{k<=m} W-_ik W-_im s_k s_m          inhibition x inhibition (positive sign:
                                                      division saturates)
    So the model is the pairwise model plus higher-order terms.

    Parameters
    ----------
    s   binary state, shape (N, trials)
    g   coincidence gain (> 0)
    """
    Lp, Lm = _log_factors(net, g)           # log(1 + g W+), log(1 + g W-)
    # log R = (log of the excitatory product) - (log of the inhibitory product).
    # The clip only prevents overflow in exp(); it is far above any value reached in practice.
    logR = np.minimum(Lp @ s - Lm @ s, EXP_CLIP)
    # (R - 1) / g
    return (np.exp(logR) - 1.0) / g


# ----------------------------------------------------------------------------------------------
# A single order of the higher-order model
# ----------------------------------------------------------------------------------------------
def _weight_powers(net, mmax):
    """Elementwise powers (W+)^r and (W-)^r for r = 1 .. mmax, computed once and cached.

    The returned lists are indexed by r; index 0 is unused (None).
    """
    key = ('pow', mmax)                     # cache key: one entry per highest power needed
    if key not in net._cache:
        net._cache[key] = ([None] + [net.Wp ** r for r in range(1, mmax + 1)],
                           [None] + [net.Wm ** r for r in range(1, mmax + 1)])
    return net._cache[key]


def order_coefficients(net, s, mmax):
    """Coefficients c_0 .. c_mmax of the power series R = sum_m g^m c_m, for a binary state s.

    Meaning of c_m:
        c_m = sum_{p+q=m} (-1)^q e_p(a) h_q(b)
        a = active excitatory inputs W+_ij s_j,  b = active inhibitory inputs W-_ik s_k
        e_p = sum of the products of p DIFFERENT excitatory inputs
        h_q = sum of the products of q inhibitory inputs, repeats allowed
    c_1 = W s is the standard model.

    How it is computed (no enumeration of tuples):
        log R = sum_r g^r t_r,   t_r = (-1)^(r+1) [ (W+)^r s - (W-)^r s ] / r
                                  (elementwise powers of the weights; valid because s is 0/1)
        and exponentiating a power series gives the recurrence
        m c_m = sum_{r=1..m} r t_r c_(m-r),   c_0 = 1.

    Returns a list [c_0, c_1, ..., c_mmax]; each entry has shape (N, trials).
    """
    WpP, WmP = _weight_powers(net, mmax)    # (W+)^r and (W-)^r
    # Coefficients t_r of the series of log R (index 0 unused).
    t = [None] + [((-1) ** (r + 1)) * (WpP[r] @ s - WmP[r] @ s) / r for r in range(1, mmax + 1)]
    # c_0 = 1 for every neuron and trial.
    c = [np.ones_like(t[1])]
    # Build c_1, c_2, ... one after the other with the recurrence.
    for m in range(1, mmax + 1):
        c.append(sum(r * t[r] * c[m - r] for r in range(1, m + 1)) / m)
    return c


def single_order_scale(net, order, signal):
    """Gain G_n of the single-order model.

    G_n is chosen so that a member receives `signal` per step when the other N f - 1 members of
    an isolated pattern fire together:
        G_n = signal / ( C(N f - 1, n - 1) * w^(n-1) )
    C(.,.) counts the groups of n-1 members and w^(n-1) is the product of their weights.
    """
    m = order - 1                           # number of presynaptic factors
    return signal / (comb(net.mean_members(), m) * net.member_weight() ** m)


def single_order_input(net, s, order, signal):
    """Input when ONLY the order-n term of the higher-order model is kept: I = G_n c_(n-1).

    With a single order, kappa and the gain are redundant, so `signal` is the only free parameter.
    order = 2 reproduces the standard model (with weight scale set by `signal`).
    """
    m = order - 1                           # order n corresponds to the coefficient c_(n-1)
    return single_order_scale(net, order, signal) * order_coefficients(net, s, m)[m]


# ----------------------------------------------------------------------------------------------
# Controls.  These are NOT the model; they test what the division by inhibition does.
# ----------------------------------------------------------------------------------------------
def control_excitation_only(net, s, g):
    """Control without division: inhibition enters only through the pairwise term.

        I = W s + [ (prod(1 + g W+ s) - 1)/g - W+ s ]

    The bracket contains the excitatory terms of second and higher degree only (the linear
    excitatory part W+ s is subtracted because W s already contains it).
    """
    Lp, _ = _log_factors(net, g)            # only the excitatory logs are needed
    return net.W @ s + (np.exp(np.minimum(Lp @ s, EXP_CLIP)) - 1.0) / g - net.Wp @ s


def control_form_a(net, s, g):
    """Control "form A": the excitatory higher-order part is divided by the inhibitory product.

        I = W s + [ (prod(1 + g W+ s) - 1)/g - W+ s ] / prod(1 + g W- s)

    Unlike in the model, the higher-order part can never become negative here.
    """
    Lp, Lm = _log_factors(net, g)
    # Excitatory terms of second and higher degree (same bracket as in control_excitation_only).
    extra = (np.exp(np.minimum(Lp @ s, EXP_CLIP)) - 1.0) / g - net.Wp @ s
    # Divide that bracket by the inhibitory product, i.e. multiply by exp(-sum of inhibitory logs).
    return net.W @ s + extra * np.exp(-np.minimum(Lm @ s, EXP_CLIP))
