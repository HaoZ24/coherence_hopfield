"""Settings shared by the experiment scripts, and a small logging helper."""
import os
import sys

# Make the package importable when a script is run from the experiments/ folder.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import coherence_hopfield as ch  # noqa: E402  (import after the path change, on purpose)

# Output folders: text logs and per-trial data go to results/, pictures to figures/.
RESULTS = os.path.join(os.path.dirname(__file__), '..', 'results')
FIGURES = os.path.join(os.path.dirname(__file__), '..', 'figures')

# The four settings compared in experiment 01: two reasonable settings per model, taken from a
# coarse scan (not tuned).  The signal is NOT equalised between the models: the higher-order
# model is allowed its larger signal in the synchronous state.
#
# Each entry maps a display name to (kappa, make_input), where make_input(net) returns the
# function s -> I of that model for the network `net`.
MODELS = {
    'Standard, kappa=6.67':        (6.67, lambda net: (lambda s: ch.standard_input(net, s))),
    'Standard, kappa=5':           (5.0,  lambda net: (lambda s: ch.standard_input(net, s))),
    'Higher-order, kappa=2, g=2':  (2.0,  lambda net: (lambda s: ch.higher_order_input(net, s, 2.0))),
    'Higher-order, kappa=1, g=5':  (1.0,  lambda net: (lambda s: ch.higher_order_input(net, s, 5.0))),
}


class Tee:
    """Callable that prints a line on the screen and also appends it to a log file in results/."""

    def __init__(self, name):
        os.makedirs(RESULTS, exist_ok=True)                 # create results/ if it is missing
        self.f = open(os.path.join(RESULTS, name), 'w')     # start a fresh log file

    def __call__(self, *a):
        line = ' '.join(str(x) for x in a)                  # same formatting as print()
        print(line, flush=True)                             # show it immediately
        self.f.write(line + '\n')                           # and keep it in the log
        self.f.flush()                                      # so the log survives an interruption
