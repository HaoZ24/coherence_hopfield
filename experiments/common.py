"""Model settings used by the experiments, and small helpers."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import coherence_hopfield as ch  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), '..', 'results')
FIGURES = os.path.join(os.path.dirname(__file__), '..', 'figures')

# Two reasonable settings per model, taken from a coarse scan (not tuned).  The signal is NOT
# equalised: the higher-order model is allowed its larger signal in the synchronous state.
#   name                       -> (kappa, function net -> (s -> I))
MODELS = {
    'Standard, kappa=6.67':        (6.67, lambda net: (lambda s: ch.standard_input(net, s))),
    'Standard, kappa=5':           (5.0,  lambda net: (lambda s: ch.standard_input(net, s))),
    'Higher-order, kappa=2, g=2':  (2.0,  lambda net: (lambda s: ch.higher_order_input(net, s, 2.0))),
    'Higher-order, kappa=1, g=5':  (1.0,  lambda net: (lambda s: ch.higher_order_input(net, s, 5.0))),
}


class Tee:
    """print to the screen and to a log file in results/"""
    def __init__(self, name):
        os.makedirs(RESULTS, exist_ok=True)
        self.f = open(os.path.join(RESULTS, name), 'w')

    def __call__(self, *a):
        line = ' '.join(str(x) for x in a)
        print(line, flush=True)
        self.f.write(line + '\n')
        self.f.flush()
