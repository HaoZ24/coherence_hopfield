"""What does the division by inhibition do?  Capacity at kappa = 2, g = 2 for

  higher-order model        I = (R - 1)/g
  control "form A"          pairwise + excitatory higher-order terms divided by the inhibitory product
  control, no division      pairwise + excitatory higher-order terms, inhibition only in the pairwise term
  standard model            I = W s  (kappa = 6.67)

Also prints the input per step that members and non-members receive when exactly the target fires.
"""
import time

import numpy as np

from common import ch, Tee

log = Tee('03_division_controls.txt')               # print and write to results/03_division_controls.txt
P_LIST = [10, 20, 35, 50, 75, 100, 150, 200, 300]   # numbers of stored patterns
G = 2.0                                             # coincidence gain used by the three higher-order variants
# name -> (kappa, make_input); make_input(net) returns the function s -> I of that variant.
CASES = {
    'Higher-order (R-1)/g, kappa=2':     (2.0, lambda net: (lambda s: ch.higher_order_input(net, s, G))),
    'Control form A, kappa=2':           (2.0, lambda net: (lambda s: ch.control_form_a(net, s, G))),
    'Control without division, kappa=2': (2.0, lambda net: (lambda s: ch.control_excitation_only(net, s, G))),
    'Standard, kappa=6.67':              (6.67, lambda net: (lambda s: ch.standard_input(net, s))),
}
t0 = time.time()

# ---- static picture: what input does each neuron get when the target pattern alone is active? ----
log('INPUT PER STEP when exactly the target fires (P = 100, 8 targets): members | non-members mean +- s.d. (max)')
for name, (kappa, make) in CASES.items():
    rng = np.random.default_rng(1)                  # the same patterns for every variant
    net = ch.build_network(800, 100, rng, kappa)
    s = net.xi[:8].T.astype(np.float32)             # eight states, each exactly one stored pattern
    I = make(net)(s)                                # input of one step in those states
    m = s > 0.5                                     # members of the active pattern
    log('  %-36s %6.2f | %6.2f +- %.2f (%.2f)' % (name, I[m].mean(), I[~m].mean(), I[~m].std(), I[~m].max()))

# ---- capacity of each variant; the non-member rate shows HOW a variant fails ----
log('CAPACITY: mean overlap (non-member rate) at P = ' + ' '.join('%d' % p for p in P_LIST))
for name, (kappa, make) in CASES.items():
    rs = [ch.point(P, make, kappa=kappa, seed=500 + P) for P in P_LIST]
    log('  %-36s ' % name + ' '.join('%4.2f(%.2f)' % (r['mean_overlap'], r['nonmember_rate'].mean()) for r in rs))
log('%.0f s' % (time.time() - t0))
