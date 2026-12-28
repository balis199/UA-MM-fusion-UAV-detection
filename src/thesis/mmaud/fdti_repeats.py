"""Define the frozen MMAUD FDTI repeat protocol."""

from thesis.mmaud.clipping import SPLITS

REPEAT_STRATEGY = "mmaud-fdti-repeats-v1"
REPEAT_BLOCKS = 50
_SPLIT_PERCENTAGES = (70, 15, 15)
REPEAT_FRACTIONS = dict(zip(SPLITS, (value / 100 for value in _SPLIT_PERCENTAGES), strict=True))


def repeat_split_counts(size: int) -> list[int]:
    quotas = [percent * size for percent in _SPLIT_PERCENTAGES]
    counts = [quota // 100 for quota in quotas]
    remaining = size - sum(counts)
    remainder_order = sorted(range(len(SPLITS)), key=lambda index: (-(quotas[index] % 100), index))
    for index in remainder_order[:remaining]:
        counts[index] += 1
    return counts
