"""Keep only ONE order of the higher-order model (same pairwise weights, no extra parameters).

Question: can a single order (e.g. the 5th) give a larger capacity, or avoid the capacity cliff?

With a single order the only free parameter is the signal scale S (input to a member per step when
the other members of an isolated pattern fire together), so S is scanned for each order.
16 trials per point, 70% of members cued, read after convergence.
"""
import pickle
import os
import time

import numpy as np

from common import ch, Tee, RESULTS

log = Tee('02_single_order.txt')
P_LIST = [20, 50, 100, 150, 200, 300, 450]
SCALES = {2: [4.5, 5, 6, 8, 10, 15], 3: [10, 15, 25, 40, 80], 4: [10, 15, 25, 40, 80], 5: [10, 15, 25, 40, 80], 7: [15, 25, 40]}
out = {}
t0 = time.time()
log('columns: mean overlap at P = %s | fraction of trials kept | at the P nearest to half kept: overlap of kept trials, trials between 0.2 and 0.8' % P_LIST)
for order, scales in SCALES.items():
    for S in scales:
        make = lambda net, order=order, S=S: (lambda s: ch.single_order_input(net, s, order, S))
        rows = []
        for P in P_LIST:
            r = ch.point(P, make, seed=300 + P)
            out[order, S, P] = r
            rows.append(r)
            if len(rows) >= 3 and max(rows[-1]['mean_overlap'], rows[-2]['mean_overlap']) < 0.08:
                break                                   # clearly past capacity
        kept = [r['kept'] for r in rows]
        j = int(np.argmin([abs(k - 0.5) + (k in (0.0, 1.0)) for k in kept]))
        o = rows[j]['overlap']
        log('order %d  S = %4.1f | ' % (order, S) + ' '.join('%4.2f' % r['mean_overlap'] for r in rows) + ' | '
            + ' '.join('%4.2f' % k for k in kept)
            + ' | P = %d: %.2f, %d/16   [%.0f s]' % (P_LIST[j], o[o > 0.5].mean() if (o > 0.5).any() else float('nan'),
                                                    int(((o > 0.2) & (o < 0.8)).sum()), time.time() - t0))
        pickle.dump(out, open(os.path.join(RESULTS, '02_single_order.pkl'), 'wb'))
