"""Checks that the implementation is the model described in the README.  Run this first.

1. g -> 0:   the higher-order input tends to the standard input W s.
2. series:   the sum of the single-order terms equals (R - 1)/g.
3. order 2:  the lowest single-order term is W s.
4. brute force: the order-3 coefficient equals the explicit sum over pairs of inputs.
5. dynamics: a neuron driven far above threshold fires on every step and its potential stays
             bounded (reset), instead of accumulating.
"""
import numpy as np

from common import ch, Tee

log = Tee('00_checks.txt')
rng = np.random.default_rng(0)
net = ch.build_network(800, 50, rng, kappa=2.0)
s = (rng.random((800, 4)) < 0.1).astype(np.float64)
s[:, 0] = net.xi[0]                                    # one column is a stored pattern
Ws = net.W.astype(np.float64) @ s

# 1
for g in (1.0, 0.1, 0.01, 0.001):
    d = np.abs(ch.higher_order_input(net, s, g) - Ws).max()
    log('g = %-6g max |higher-order - W s| = %.4f' % (g, d))
assert np.abs(ch.higher_order_input(net, s, 1e-3) - Ws).max() < 5e-3

# 2, 3
g = 0.3
c = ch.order_coefficients(net, s, 10)
series = sum(g ** (m - 1) * c[m] for m in range(1, 11))
d2 = np.abs(series - ch.higher_order_input(net, s, g)).max()
d3 = np.abs(c[1] - Ws).max()
log('sum of orders 2..11 vs (R-1)/g at g = 0.3: max difference %.1e' % d2)
log('order-2 term vs W s: max difference %.1e' % d3)
assert d2 < 1e-4 and d3 < 1e-4

# 4: c_2 = e_2(a) - e_1(a) h_1(b) + h_2(b),  a = active excitatory inputs, b = active inhibitory inputs
i, col = 5, 1
a = (net.Wp[i] * s[:, col]).astype(np.float64)
b = (net.Wm[i] * s[:, col]).astype(np.float64)
e2 = (a.sum() ** 2 - (a ** 2).sum()) / 2               # pairs of different excitatory inputs
h2 = (b.sum() ** 2 + (b ** 2).sum()) / 2               # pairs of inhibitory inputs, repeats allowed
brute = e2 - a.sum() * b.sum() + h2
log('order-3 coefficient, recurrence %.6e vs explicit pairs %.6e' % (c[2][i, col], brute))
assert abs(c[2][i, col] - brute) < 1e-6 * max(1, abs(brute))

# 5
net1 = ch.build_network(800, 1, rng, kappa=6.67)
r = ch.run(net1, np.array([0]), lambda x: ch.standard_input(net1, x), rng, cue_frac=1.0)
hm = r['h_final'][r['members']]
log('one stored pattern, standard model: member rate %.2f, member potential %.1f +- %.1f (bounded: reset works)'
    % (r['member_rate'][0], hm.mean(), hm.std()))
assert r['member_rate'][0] > 0.95 and hm.max() < 20
log('all checks passed')
