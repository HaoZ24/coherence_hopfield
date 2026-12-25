"""Keep only ONE order of the higher-order model (same pairwise weights, no extra parameters).

Question: can a single order (e.g. the 5th) give a larger capacity, or avoid the capacity cliff?

With a single order the only free parameter is the signal scale S (input to a member per step
when the other members of an isolated pattern fire together), so S is scanned for each order.
16 trials per point, 70% of members cued, read after convergence.
"""
import pickle
import os
import time

import numpy as np

from common import ch, Tee, RESULTS

log = Tee('02_single_order.txt')                    # print and write to results/02_single_order.txt
P_LIST = [20, 50, 100, 150, 200, 300, 450]          # numbers of stored patterns
# Signal scales scanned for each order (order 2 = standard model needs smaller values).
SCALES = {2: [4.5, 5, 6, 8, 10, 15], 3: [10, 15, 25, 40, 80], 4: [10, 15, 25, 40, 80],
          5: [10, 15, 25, 40, 80], 7: [15, 25, 40]}
out = {}                                            # (order, S, P) -> result of ch.point
t0 = time.time()
log('columns: mean overlap at P = %s | fraction of trials kept | at the P nearest to half kept: '
    'overlap of kept trials, trials between 0.2 and 0.8' % P_LIST)
for order, scales in SCALES.items():
    for S in scales:
        # Input function of this model.  order and S are bound as default arguments so that
        # each lambda keeps its own values.
        make = lambda net, order=order, S=S: (lambda s: ch.single_order_input(net, s, order, S))
        rows = []
        for P in P_LIST:
            r = ch.point(P, make, seed=300 + P)     # the same networks and targets for every model
            out[order, S, P] = r
            rows.append(r)
            # Stop once two successive pattern counts give (almost) no recall: past capacity.
            if len(rows) >= 3 and max(rows[-1]['mean_overlap'], rows[-2]['mean_overlap']) < 0.08:
                break
        kept = [r['kept'] for r in rows]            # fraction of trials with overlap > 0.5
        # Index of the pattern count whose kept fraction is closest to one half
        # (points where all or no trials are kept are penalised: they say nothing about the transition).
        j = int(np.argmin([abs(k - 0.5) + (k in (0.0, 1.0)) for k in kept]))
        o = rows[j]['overlap']                      # per-trial overlaps at that pattern count
        log('order %d  S = %4.1f | ' % (order, S) + ' '.join('%4.2f' % r['mean_overlap'] for r in rows) + ' | '
            + ' '.join('%4.2f' % k for k in kept)
            + ' | P = %d: %.2f, %d/16   [%.0f s]' % (
                P_LIST[j],
                o[o > 0.5].mean() if (o > 0.5).any() else float('nan'),   # quality of the successful trials
                int(((o > 0.2) & (o < 0.8)).sum()),                      # trials that are neither success nor failure
                time.time() - t0))
        # Save after every model so that an interrupted run keeps its results.
        pickle.dump(out, open(os.path.join(RESULTS, '02_single_order.pkl'), 'wb'))
