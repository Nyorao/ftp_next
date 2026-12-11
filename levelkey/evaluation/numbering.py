"""Level-numbering errors from the native 20x20 confusion matrix."""
import numpy as np


def numbering_metrics(confusion):
    cm = np.asarray(confusion, dtype=np.int64)
    if cm.shape != (20, 20) or (cm < 0).any():
        raise ValueError('Expected a nonnegative 20 by 20 confusion matrix')
    result, totals = {}, np.zeros(4, dtype=np.int64)
    for name, ids in (('vertebra', np.arange(1, 10)), ('disc', np.arange(11, 20))):
        block = cm[np.ix_(ids, ids)]
        gt, covered = cm[ids].sum(), block.sum()
        wrong = covered - np.trace(block)
        distance = np.abs(ids[:, None] - ids[None])
        one = block[distance == 1].sum()
        totals += (gt, covered, wrong, one)
        result[name] = dict(numbered_gt=int(gt), tissue_correct=int(covered), wrong=int(wrong),
            wrong_one=int(one), wrong_multiple=int(wrong-one),
            wrong_level_percent=100*wrong/gt if gt else None,
            conditional_wrong_level_percent=100*wrong/covered if covered else None,
            tissue_coverage_percent=100*covered/gt if gt else None)
    gt, covered, wrong, one = totals
    result.update(numbered_gt=int(gt), tissue_correct=int(covered), wrong=int(wrong),
        wrong_one=int(one), wrong_multiple=int(wrong-one),
        wrong_level_percent=100*wrong/gt if gt else None,
        conditional_wrong_level_percent=100*wrong/covered if covered else None,
        tissue_coverage_percent=100*covered/gt if gt else None)
    return result


def distance_bin(distance):
    return '0_5mm' if distance <= 5 else ('5_15mm' if distance <= 15 else 'over15mm')


def case_mean(values):
    values = [float(v) for v in values if v is not None]
    return float(np.mean(values)) if values else None
