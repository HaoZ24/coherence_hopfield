"""Stochastic dynamics shared by all models.

One time step, for every neuron i:

    h_i  <-  (1 - alpha) * h_i * (1 - s_i)  +  I_i         leaky accumulation, RESET after a spike
    s_i  ~   Bernoulli( sigmoid( beta * (h_i - theta) ) )   stochastic firing

The reset (factor 1 - s_i) is essential.  With an accumulation window but no reset, a neuron that
fires on every step keeps adding its input and its potential grows without bound.  Results
obtained without reset are artifacts and are not part of this repository.

Retrieval quality is read ONLY after convergence: the correlation between each neuron's firing
rate in a window of WIN steps and the target pattern ("overlap") must agree within TOL over
three consecutive windows, and at least t_min steps must have passed.
"""
import numpy as np

from .model import build_network

ALPHA = 0.15     # leak per step; the accumulation window is about 1/ALPHA steps
BETA = 5.0       # slope of the firing probability (fixed; never swept)
THETA = 3.0      # firing threshold (fixed; never rescaled together with the weights)
WIN = 200        # number of steps in one measurement window
TOL = 0.03       # two windows "agree" if their overlaps differ by at most this


def _zscore_columns(A):
    """Subtract the mean of each column and scale each column to unit length.

    The dot product of two such columns is their Pearson correlation.  A constant column (for
    example a silent network) gets length ~0 and therefore correlation 0.
    """
    A = A - A.mean(0)
    return A / np.maximum(np.linalg.norm(A, axis=0), 1e-9)


def _sigmoid(x):
    """Logistic function; the argument is clipped so that exp() cannot overflow."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def run(net, targets, input_fn, rng, *,
        theta=THETA, alpha=ALPHA, beta=BETA,
        cue_frac=0.7, cue_amp=4.5, cue_steps=30,
        noise_sd=0.0, noise_from=None,
        p_drop=0.0,
        volley_spread=None,
        t_min=1000, t_max=4000):
    """Simulate len(targets) independent recall trials in parallel (one column per trial).

    Parameters
    ----------
    net            the Network
    targets        indices of the patterns to recall, one trial per entry
    input_fn       function s -> I giving the recurrent input of the model; s has shape (N, trials)
    rng            numpy random Generator (cue selection, firing, noise)
    theta, alpha, beta
                   threshold, leak and slope of the dynamics (see the top of this file)
    cue_frac       fraction of the target's members that receive the cue
    cue_amp, cue_steps
                   external current per step given to the cued members during the first
                   `cue_steps` steps.  Every cued neuron gets the same current.
    noise_sd, noise_from
                   Gaussian noise with this s.d. is added to every membrane potential on every
                   step from step `noise_from` on (used after recall, to test stability).
                   noise_from=None means no noise.
    p_drop         each spike is lost on its way to the other neurons with this probability
                   (lost for all its targets).  The neuron that fired still resets.
    volley_spread  None: normal cue current.  Otherwise NO cue current is given; instead every
                   cued member is forced to fire exactly once -- all in step 0 if
                   volley_spread == 1, or each at a random step in [0, volley_spread).
                   This tests whether ignition needs synchronous input.
    t_min, t_max   earliest step at which convergence may be declared; latest step at which the
                   simulation stops even without convergence.

    Returns
    -------
    dict with, per trial,
      overlap         correlation of the firing rates in the last window with the target pattern
      converged       True if the convergence test was met (False if stopped at t_max)
      member_rate     mean firing probability per step of the target's members, last window
      nonmember_rate  the same for all other neurons
    and
      steps           number of steps simulated
      h_final         membrane potentials at the end, shape (N, trials)
      members         boolean mask of the target's members, shape (N, trials)
    """
    N, B = net.N, len(targets)                              # neurons, trials
    target = net.xi[targets].T.astype(np.float32)           # N x trials; column b is the target of trial b
    members = target > 0.5                                  # boolean version of the same array
    target_z = _zscore_columns(target)                      # standardised targets, for the correlation

    # ---- choose which members of each target are cued ----
    cued = np.zeros((N, B), dtype=bool)
    for b, mu in enumerate(targets):
        idx = np.flatnonzero(net.xi[mu])                    # indices of the members of pattern mu
        n_cued = int(round(cue_frac * len(idx)))            # how many of them are cued
        cued[rng.choice(idx, n_cued, replace=False), b] = True
    # External current: cue_amp for cued neurons, 0 for all others.
    cue_current = np.where(cued, np.float32(cue_amp), np.float32(0))
    if volley_spread is not None:
        # Step at which each cued neuron is forced to fire once; -1 means "never" (not cued).
        fire_at = np.where(cued, rng.integers(0, volley_spread, size=(N, B)), -1)

    # ---- state ----
    h = np.zeros((N, B), np.float32)                        # membrane potentials start at 0
    s = np.zeros((N, B), np.float32)                        # nobody has fired yet
    counts = np.zeros((N, B), np.float32)                   # spike counts in the current window
    history = []                                            # overlap of every finished window
    # Convergence is tested only after t_min steps (counted from the start of the noise, if any).
    start_check = t_min if noise_from is None else noise_from + t_min
    t = 0
    while True:
        # Spikes that actually reach the other neurons: each is lost with probability p_drop.
        sent = s if p_drop == 0 else s * (rng.random((N, B)) >= p_drop)
        # Recurrent input of this step, computed by the chosen model from the received spikes.
        I = input_fn(sent.astype(np.float32))
        # External cue current during the first cue_steps steps (not in the volley protocol).
        if volley_spread is None and t < cue_steps:
            I = I + cue_current
        # Leaky accumulation with reset: a neuron that fired on the previous step (s = 1) starts
        # again from 0; the others keep a fraction (1 - alpha) of their potential.  The reset
        # uses the neuron's own spike s, whether or not that spike was lost on the way out.
        h = ((1 - alpha) * h * (1 - s) + I).astype(np.float32)
        # Optional membrane noise after step noise_from.
        if noise_from is not None and t >= noise_from and noise_sd > 0:
            h += noise_sd * rng.standard_normal((N, B)).astype(np.float32)
        # Stochastic firing with probability sigmoid(beta (h - theta)).
        s = (rng.random((N, B)) < _sigmoid(beta * (h - theta))).astype(np.float32)
        # Volley protocol: add the forced spikes scheduled for this step.
        if volley_spread is not None:
            s = np.maximum(s, (fire_at == t).astype(np.float32))
        counts += s                                         # accumulate spikes for the window
        t += 1
        # ---- end of a measurement window ----
        if t % WIN == 0:
            rate = counts / WIN                             # firing probability per step of each neuron
            counts[:] = 0                                   # start a new window
            # Overlap = correlation between the rate vector and the target, one value per trial.
            history.append((_zscore_columns(rate) * target_z).sum(0))
            if len(history) >= 3 and t >= start_check:
                last = np.array(history[-3:])               # overlaps of the last three windows
                # Converged if the three overlaps lie within TOL of each other.
                converged = (last.max(0) - last.min(0)) <= TOL
                if converged.all() or t >= t_max:
                    return dict(overlap=history[-1], converged=converged, steps=t,
                                member_rate=(rate * members).sum(0) / members.sum(0),
                                nonmember_rate=(rate * ~members).sum(0) / (~members).sum(0),
                                h_final=h, members=members)


def point(P, make_input, *, N=800, kappa=1.0, seed=0, nets=2, trials=8, **run_kwargs):
    """One data point: `nets` random networks, `trials` targets in each (16 trials by default).

    Parameters
    ----------
    P            number of stored patterns
    make_input   function net -> (function s -> I); builds the model's input for a given network
    N, kappa     network size and weight scale
    seed         seed of the random generator used for everything in this data point
    nets, trials number of networks and of targets per network
    run_kwargs   passed on to run() (cue, noise, lost spikes, volley, ...)

    Returns
    -------
    dict with the per-trial arrays 'overlap', 'member_rate', 'nonmember_rate', 'converged' and
      mean_overlap  mean of the overlaps
      kept          fraction of trials whose overlap exceeds 0.5
    """
    rng = np.random.default_rng(seed)
    out = dict(overlap=[], member_rate=[], nonmember_rate=[], converged=[])
    for _ in range(nets):
        net = build_network(N, P, rng, kappa)                           # a new random network
        chosen = rng.choice(P, min(P, trials), replace=False)           # different targets
        r = run(net, chosen, make_input(net), rng, **run_kwargs)        # all trials in parallel
        for k in out:                                                   # collect per-trial results
            out[k].extend(r[k])
    out = {k: np.array(v) for k, v in out.items()}
    out['mean_overlap'] = float(out['overlap'].mean())
    out['kept'] = float((out['overlap'] > 0.5).mean())
    return out
