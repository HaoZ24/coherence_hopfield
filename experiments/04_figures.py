"""Draw the figures from the saved results of experiments 01 and 02 (run those first)."""
import os
import pickle

import matplotlib
matplotlib.use('Agg')                               # draw to files; no display needed
import matplotlib.pyplot as plt
import numpy as np

from common import MODELS, RESULTS, FIGURES

os.makedirs(FIGURES, exist_ok=True)
# Plain style: small type, no top/right frame lines, no legend box.
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'savefig.dpi': 300})

# ------------------------------------------------------------------ figure for experiment 01
B = pickle.load(open(os.path.join(RESULTS, '01_property_battery.pkl'), 'rb'))
# One colour, marker and line style per model: blue = standard, brown/orange = higher-order.
STYLE = dict(zip(MODELS, [('#1f4e79', 'o', '-'), ('#4f86b8', 's', '--'), ('#8c2d04', '^', '-'), ('#d2691e', 'D', '--')]))
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.9))
axs = axs.ravel()                                   # six panels, addressed as axs[0] .. axs[5]


def draw(ax, x, key, value=lambda v: v):
    """Plot one curve per model: the saved entry B[(model,) + key] against x."""
    for name in MODELS:
        c, m, ls = STYLE[name]
        ax.plot(x, [value(v) for v in B[(name,) + key]], color=c, marker=m, ls=ls, lw=1.2, ms=3.5, label=name)
    ax.set_ylim(-0.06, 1.08)                        # all quantities lie between 0 and 1


# Panel 1: capacity (log axis for the number of patterns).
draw(axs[0], B['P_CAP'], ('capacity',), lambda r: r['mean_overlap'])
axs[0].set_xscale('log'); axs[0].set_xticks([10, 30, 100, 300]); axs[0].set_xticklabels(['10', '30', '100', '300']); axs[0].minorticks_off()
axs[0].set(xlabel='Stored patterns', ylabel='Overlap after convergence', title='Capacity')
# Panels 2 and 3: partial cue with a strong and with a weak cue current.
draw(axs[1], B['FRACS'], ('cue', 'strong')); axs[1].set(xlabel='Fraction of members cued', title='Partial cue, strong')
draw(axs[2], B['FRACS'], ('cue', 'weak')); axs[2].set(xlabel='Fraction of members cued', title='Partial cue, weak')
# Panel 4: membrane noise after recall.
draw(axs[3], B['SIGMAS'], ('noise',)); axs[3].set(xlabel='Membrane noise s.d. (threshold 3)', ylabel='Fraction of trials kept', title='Noise after recall')
# Panel 5: lost spikes.
draw(axs[4], B['DROPS'], ('drop',)); axs[4].set(xlabel='Probability a spike is lost', title='Lost spikes')
# Panel 6: timing test with ALL members firing once (last entry of each list), for three spreads.
for name in MODELS:
    c, m, ls = STYLE[name]
    axs[5].plot([0, 1, 2], [B[name, 'timing', sp][-1] for sp in (1, 5, 15)], color=c, marker=m, ls=ls, lw=1.2, ms=3.5)
axs[5].set_xticks([0, 1, 2]); axs[5].set_xticklabels(['1 step', '5 steps', '15 steps']); axs[5].set_ylim(-0.06, 1.08); axs[5].margins(x=0.12)
axs[5].set(xlabel='One spike per member, spread over', title='Ignition by a single volley')
# One legend for the whole figure, below the panels.
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=2)
fig.tight_layout(rect=(0, 0.1, 1, 1))               # leave room for the legend
fig.savefig(os.path.join(FIGURES, 'property_battery.png'))
plt.close(fig)

# ------------------------------------------------------------------ figure for experiment 02
S = pickle.load(open(os.path.join(RESULTS, '02_single_order.pkl'), 'rb'))
orders = sorted({k[0] for k in S})                  # the orders that were simulated
fig, axs = plt.subplots(1, len(orders), figsize=(7.2, 2.3), sharey=True)
for ax, order in zip(axs, orders):                  # one panel per order
    scales = sorted({k[1] for k in S if k[0] == order})
    for i, sc in enumerate(scales):                 # one curve per signal scale S
        Ps = sorted(k[2] for k in S if k[:2] == (order, sc))
        ax.plot(Ps, [S[order, sc, P]['kept'] for P in Ps], marker='o', ms=2.5, lw=1,
                color=plt.cm.viridis(i / max(1, len(scales) - 1)), label='S = %g' % sc)
    ax.set_xscale('log'); ax.set_xticks([20, 100, 450]); ax.set_xticklabels(['20', '100', '450']); ax.minorticks_off()
    ax.set(title='Order %d only' % order, xlabel='Stored patterns'); ax.legend(fontsize=6, handlelength=1)
axs[0].set_ylabel('Fraction of trials recalled')
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, 'single_order_capacity.png'))
print('figures written')
