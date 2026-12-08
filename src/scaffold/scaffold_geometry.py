"""Pure geometry and selection rules for the noising-greedy pilot."""


def neighborhood(revealed, target, k, canvas):
    assert target in revealed and len(revealed) > k > 0
    neighbors = sorted(revealed - {target}, key=lambda j: (abs(j-target), j))[:k]
    lo = min([target, *neighbors])
    hi = max([target, *neighbors]) + 1
    assert 0 <= lo < hi <= canvas
    assert set(j for j in revealed if lo <= j < hi and j != target) == set(neighbors)
    return dict(read=[lo, hi], neighbors=sorted(neighbors))


def compatible(a, b):
    i, j = a['position'], b['position']
    return not (a['read'][0] <= j < a['read'][1] or b['read'][0] <= i < b['read'][1])


def pack(candidates):
    """Exact maximum cardinality, then minimum summed singleton KL.

    Read intervals contain their write positions. For position-ordered writes,
    compatibility of adjacent selected intervals implies all-pairs compatibility.
    This is a longest path on the compatibility DAG, O(n^2).
    """
    cs = sorted(candidates, key=lambda c: c['position'])
    assert len({c['position'] for c in cs}) == len(cs)
    assert all(c['read'][0] <= c['position'] < c['read'][1] for c in cs)
    if not cs:
        return []
    counts, costs, parents = [], [], []
    for j, c in enumerate(cs):
        count, cost, parent = 1, c['singleton_kl'], -1
        for i in range(j):
            if compatible(cs[i], c):
                candidate = counts[i]+1, costs[i]+c['singleton_kl']
                if (-candidate[0], candidate[1]) < (-count, cost):
                    count, cost, parent = *candidate, i
        counts.append(count); costs.append(cost); parents.append(parent)
    j = min(range(len(cs)), key=lambda i: (-counts[i], costs[i], i))
    selected = []
    while j >= 0:
        selected.append(cs[j]); j = parents[j]
    return selected[::-1]


def qualifies(candidate, probability_floor, kl_threshold):
    return (candidate['local_gold_probability'] >= probability_floor
            and candidate['singleton_global_gold_probability'] >= probability_floor
            and candidate['singleton_kl'] <= kl_threshold)


def joint_violation(action, probability_floor, kl_threshold):
    return (action['local_gold_probability'] < probability_floor
            or action['global_gold_probability'] < probability_floor
            or action['kl'] > kl_threshold)


def worst_violation(actions, probability_floor, kl_threshold):
    bad = [a for a in actions if joint_violation(a, probability_floor, kl_threshold)]
    if not bad:
        return None
    return max(bad, key=lambda a: (max(a['kl']/kl_threshold,
        probability_floor/max(a['global_gold_probability'], 1e-30),
        probability_floor/max(a['local_gold_probability'], 1e-30)), -a['position']))


def canvas_state(gold, revealed, canvas, mask):
    return [gold[i] if i in revealed else mask for i in range(canvas)]


def cache_key(target, read, state, mask):
    lo, hi = read
    return target, lo, hi, tuple(mask if j == target else state[j] for j in range(lo, hi))
