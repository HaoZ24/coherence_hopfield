#!/bin/sh
# Reproduce every log in results/ and every figure in figures/ (about 25 minutes on 2 CPU cores).
set -e
cd "$(dirname "$0")/experiments"
python 00_checks.py
python 01_property_battery.py
python 02_single_order.py
python 03_division_controls.py
python 04_figures.py
