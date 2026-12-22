"""Audit your own harness: start from the reference one and swap in your code.

    python -m benchaudit --target examples.my_harness:HARNESS
"""

from dataclasses import replace

from benchaudit.harnesses import FIXED


def interpolated_percentile(values, p):
    """A common choice that is not nearest-rank: linear interpolation."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


HARNESS = replace(FIXED, name="my_harness", percentile=interpolated_percentile)
