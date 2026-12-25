"""Stochastic dynamics shared by all models.

One time step for every neuron i:

    h_i  <-  (1 - alpha) * h_i * (1 - s_i)  +  I_i        leaky accumulation; RESET to 0 after a spike
    s_i  ~   Bernoulli( sigmoid( beta * (h_i - theta) ) )  stochastic firing

The reset is essential: with an accumulation window but no reset, a neuron that fires on every step
keeps accumulating its input and its potential grows without bound.  Results obtained without reset
are artifacts and are not part of this repository.

Retrieval quality is read ONLY after convergence: the correlation between each neuron's firing rate
in a window of `WIN` steps and the target pattern must agree within `TOL` over three consecutive
windows (and at least `t_min` steps must have passed).
"""
import numpy as np

from .model import build_network

ALPHA = 0.15     # leak per step (window of about 1/alpha steps)
BETA = 5.0       # slope of the firing probability (fixed, never swept)
THETA = 3.0      # threshold (fixed, never rescaled with the weights)
WIN = 200        # steps per measurement window
TOL = 0.03       # convergence tolerance on the windowed overlap


def _zscore_columns(A):
    A = A - A.mean(0)
    return A / np.maximum(np.linalg.norm(A, axis=0), 1e-9)


def _sigmoid(x):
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
    net, targets   network and the indices of the patterns to recall (one trial each)
    input_fn       function s -> I giving the recurrent input of the model, s of shape (N, trials)
    cue_frac       fraction of the target's members that are cued
    cue_amp, cue_steps
                   external current per step to the cued members during the first `cue_steps` steps.
                   The same current goes to every cued neuron (no per-neuron scaling).
    noise_sd, noise_from
                   Gaussian noise of this s.d. added to the membrane potential on every step from
                   step `noise_from` on (use it after recall to test the stability of the state).
    p_drop         probability that a spike is lost on its way out (for all its targets) on each step.
                   The neuron itself still resets.
    volley_spread  if not None, NO cue current is given.  Instead every cued member is made to fire
                   exactly once: all in step 0 if volley_spread == 1, or each at a random step in
                   [0, volley_spread).  This tests whether ignition needs synchronous input.

    Returns a dict with, per trial:
      overlap  correlation of the firing rates in the last window with the target pattern
      member_rate, nonmember_rate   mean firing probability per step in the last window
      steps    number of steps simulated;  converged  whether the convergence test was met
      h_final  membrane potentials at the end (N x trials);  members  boolean mask (N x trials)
    """
    N, B = net.N, len(targets)
    target = net.xi[targets].T.astype(np.float32)          # N x trials
    members = target > 0.5
    target_z = _zscore_columns(target)

    # which members are cued
    cued = np.zeros((N, B), dtype=bool)
    for b, mu in enumerate(targets):
        idx = np.flatnonzero(net.xi[mu])
        cued[rng.choice(idx, int(round(cue_frac * len(idx))), replace=False), b] = True
    cue_current = np.where(cued, np.float32(cue_amp), np.float32(0))
    if volley_spread is not None:
        fire_at = np.where(cued, rng.integers(0, volley_spread, size=(N, B)), -1)

    h = np.zeros((N, B), np.float32)
    s = np.zeros((N, B), np.float32)
    counts = np.zeros((N, B), np.float32)
    history = []
    start_check = t_min if noise_from is None else noise_from + t_min
    t = 0
    while True:
        # spikes that reach the other neurons (some may be lost)
        sent = s if p_drop == 0 else s * (rng.random((N, B)) >= p_drop)
        I = input_fn(sent.astype(np.float32))
        if volley_spread is None and t < cue_steps:
            I = I + cue_current
        h = ((1 - alpha) * h * (1 - s) + I).astype(np.float32)      # reset uses the neuron's own spike
        if noise_from is not None and t >= noise_from and noise_sd > 0:
            h += noise_sd * rng.standard_normal((N, B)).astype(np.float32)
        s = (rng.random((N, B)) < _sigmoid(beta * (h - theta))).astype(np.float32)
        if volley_spread is not None:
            s = np.maximum(s, (fire_at == t).astype(np.float32))
        counts += s
        t += 1
        if t % WIN == 0:
            rate = counts / WIN
            counts[:] = 0
            history.append((_zscore_columns(rate) * target_z).sum(0))
            if len(history) >= 3 and t >= start_check:
                last = np.array(history[-3:])
                converged = (last.max(0) - last.min(0)) <= TOL
                if converged.all() or t >= t_max:
                    return dict(overlap=history[-1], converged=converged, steps=t,
                                member_rate=(rate * members).sum(0) / members.sum(0),
                                nonmember_rate=(rate * ~members).sum(0) / (~members).sum(0),
                                h_final=h, members=members)


def point(P, make_input, *, N=800, kappa=1.0, seed=0, nets=2, trials=8, **run_kwargs):
    """One data point: `nets` random networks x `trials` targets each (16 trials by default).

    make_input(net) must return the function s -> I for that network.
    Returns per-trial arrays plus summary numbers (mean overlap; fraction of trials with overlap > 0.5).
    """
    rng = np.random.default_rng(seed)
    out = dict(overlap=[], member_rate=[], nonmember_rate=[], converged=[])
    for _ in range(nets):
        net = build_network(N, P, rng, kappa)
        r = run(net, rng.choice(P, min(P, trials), replace=False), make_input(net), rng, **run_kwargs)
        for k in out:
            out[k].extend(r[k])
    out = {k: np.array(v) for k, v in out.items()}
    out['mean_overlap'] = float(out['overlap'].mean())
    out['kept'] = float((out['overlap'] > 0.5).mean())
    return out
