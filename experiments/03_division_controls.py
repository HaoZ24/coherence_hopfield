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

log = Tee('03_division_controls.txt')
P_LIST = [10, 20, 35, 50, 75, 100, 150, 200, 300]
G = 2.0
CASES = {
    'Higher-order (R-1)/g, kappa=2':     (2.0, lambda net: (lambda s: ch.higher_order_input(net, s, G))),
    'Control form A, kappa=2':           (2.0, lambda net: (lambda s: ch.control_form_a(net, s, G))),
    'Control without division, kappa=2': (2.0, lambda net: (lambda s: ch.control_excitation_only(net, s, G))),
    'Standard, kappa=6.67':              (6.67, lambda net: (lambda s: ch.standard_input(net, s))),
}
t0 = time.time()
log('INPUT PER STEP when exactly the target fires (P = 100, 8 targets): members | non-members mean +- s.d. (max)')
for name, (kappa, make) in CASES.items():
    rng = np.random.default_rng(1)
    net = ch.build_network(800, 100, rng, kappa)
    s = net.xi[:8].T.astype(np.float32)
    I = make(net)(s)
    m = s > 0.5
    log('  %-36s %6.2f | %6.2f +- %.2f (%.2f)' % (name, I[m].mean(), I[~m].mean(), I[~m].std(), I[~m].max()))

log('CAPACITY: mean overlap (non-member rate) at P = ' + ' '.join('%d' % p for p in P_LIST))
for name, (kappa, make) in CASES.items():
    rs = [ch.point(P, make, kappa=kappa, seed=500 + P) for P in P_LIST]
    log('  %-36s ' % name + ' '.join('%4.2f(%.2f)' % (r['mean_overlap'], r['nonmember_rate'].mean()) for r in rs))
log('%.0f s' % (time.time() - t0))
