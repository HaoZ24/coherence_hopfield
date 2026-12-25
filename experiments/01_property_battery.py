"""Does the same property hold for the standard and for the higher-order model?

Each model at two reasonable settings (see common.MODELS).  Every number is the mean of 16 trials
(2 networks x 8 targets) read after convergence.  N = 800, threshold 3, slope 5, leak 0.15.

  capacity      overlap vs number of stored patterns (70% of members cued, strong cue)
  partial cue   overlap vs fraction of members cued, strong (4.5 per step) and weak (1.2 per step) cue
  noise         fraction of trials still on the pattern when membrane noise is switched on after recall
  lost spikes   overlap when every spike is lost with a given probability
  timing        no cue current; every chosen member fires exactly once, all in one step or spread
                over 5 / 15 steps
"""
import pickle
import os
import time

from common import ch, MODELS, Tee, RESULTS

log = Tee('01_property_battery.txt')
P_CAP = [10, 20, 35, 50, 75, 100, 150, 200, 300]
FRACS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
SIGMAS = [0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 4.5]
DROPS = [0.1, 0.2, 0.3, 0.4]
VFRACS = [0.3, 0.5, 0.7, 1.0]
P_TEST = 20                                   # number of stored patterns in all tests except capacity
out = dict(P_CAP=P_CAP, FRACS=FRACS, SIGMAS=SIGMAS, DROPS=DROPS, VFRACS=VFRACS)
t0 = time.time()


def pt(name, P=P_TEST, **kw):
    kappa, make = MODELS[name]
    return ch.point(P, make, kappa=kappa, **kw)


log('CAPACITY: mean overlap at P = ' + ' '.join('%4d' % p for p in P_CAP))
for name in MODELS:
    out[name, 'capacity'] = [pt(name, P=P, seed=200 + P) for P in P_CAP]
    log('  %-28s ' % name + ' '.join('%4.2f' % r['mean_overlap'] for r in out[name, 'capacity']))

log('STATE AFTER RECALL at %d patterns: member rate / non-member rate per step' % P_TEST)
for name in MODELS:
    r = pt(name, seed=1)
    out[name, 'state'] = r
    log('  %-28s %.2f / %.3f' % (name, r['member_rate'].mean(), r['nonmember_rate'].mean()))

log('PARTIAL CUE: mean overlap at cued fraction ' + ' '.join('%4.1f' % x for x in FRACS))
for amp, label in ((4.5, 'strong'), (1.2, 'weak')):
    for name in MODELS:
        out[name, 'cue', label] = [pt(name, seed=40 + i, cue_frac=fr, cue_amp=amp)['mean_overlap'] for i, fr in enumerate(FRACS)]
        log('  %-6s %-28s ' % (label, name) + ' '.join('%4.2f' % v for v in out[name, 'cue', label]))

log('MEMBRANE NOISE after recall (from step 600): fraction of trials kept at s.d. ' + ' '.join('%4.1f' % x for x in SIGMAS))
for name in MODELS:
    out[name, 'noise'] = [pt(name, seed=70 + i, noise_sd=sd, noise_from=600)['kept'] for i, sd in enumerate(SIGMAS)]
    log('  %-28s ' % name + ' '.join('%4.2f' % v for v in out[name, 'noise']))

log('LOST SPIKES: mean overlap at loss probability ' + ' '.join('%4.1f' % x for x in DROPS))
for name in MODELS:
    out[name, 'drop'] = [pt(name, seed=90 + i, p_drop=p)['mean_overlap'] for i, p in enumerate(DROPS)]
    log('  %-28s ' % name + ' '.join('%4.2f' % v for v in out[name, 'drop']))

log('TIMING (no cue current, one spike per chosen member): mean overlap at fraction of members ' + ' '.join('%4.1f' % x for x in VFRACS))
for spread in (1, 5, 15):
    for name in MODELS:
        out[name, 'timing', spread] = [pt(name, seed=120 + i, cue_frac=fr, volley_spread=spread)['mean_overlap'] for i, fr in enumerate(VFRACS)]
        log('  spread over %2d step(s)  %-28s ' % (spread, name) + ' '.join('%4.2f' % v for v in out[name, 'timing', spread]))

pickle.dump(out, open(os.path.join(RESULTS, '01_property_battery.pkl'), 'wb'))
log('%.0f s' % (time.time() - t0))
