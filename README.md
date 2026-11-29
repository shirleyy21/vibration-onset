# Vibration trend classification and onset estimation

`main.py` (Python 3.13, standard library only) reads every `*.in` in `MAKEFUN_INPUT_DIR` and writes the matching `*.out` to `MAKEFUN_OUTPUT_DIR`.

Method, on log amplitudes:

1. Floor readings: the widest gap in the sorted values, kept only if the low side is floor-like. Isolated lows/highs are glitches (counted as active for rules A/B, ignored for levels). Elevated decaying readings right after a restart are dropped.
2. Rules A and B on active readings. Rule C: a clear departure in only the last 2-5 readings within 7 days, unless it is a restart transient or a return to an earlier level.
3. Readings are binned (half a day) and fitted with step/ramp, hinge rise (power and log(1+u/s) shapes) and spike (pre/elevated/post) models over onsets allowed by the confirmation rules.
4. Each model counts only if its own evidence holds (size against noise and earlier operating levels, persistence, recovery); otherwise no_change.
