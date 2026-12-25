"""Coherent Hopfield: an associative memory in which coincident spikes receive a supralinear gain.

Modules
-------
model     network construction and the per-step input of each model
simulate  stochastic dynamics (leaky window, reset after a spike), cue protocols, convergence test
"""
# Re-export the public functions so that scripts can simply write `import coherence_hopfield as ch`.
from .model import (Network, build_network, standard_input, higher_order_input,
                    order_coefficients, single_order_input, single_order_scale,
                    control_excitation_only, control_form_a)
from .simulate import run, point
