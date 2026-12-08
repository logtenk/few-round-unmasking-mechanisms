"""Gold-assisted fixed-scaffold reachability. No torch dependency.

An edge commits a nonempty subset of positions whose raw predictions are all
gold-correct in ONE common pre-commit state. Predictions are never stitched
together across states. Found witnesses are upper bounds on minimum depth.
"""
from itertools import combinations


def bits(mask, size):
    return [i for i in range(size) if mask >> i & 1]


def subsets(mask, size, limit=None):
    indices = bits(mask, size)
    total = (1 << len(indices)) - 1
    if limit is None or total <= limit:
        return [sum(1 << i for i in c) for n in range(len(indices), 0, -1)
                for c in combinations(indices, n)], False
    # Preserve maximal, singleton and intermediate-size actions. Taking every
    # currently correct token can destroy all paths to the fixed target.
    chosen = [mask] + [1 << i for i in indices]
    iterators = [iter(combinations(indices, n)) for n in range(len(indices)-1, 1, -1)]
    while len(chosen) < limit and iterators:
        remaining = []
        for iterator in iterators:
            try:
                chosen.append(sum(1 << i for i in next(iterator)))
                remaining.append(iterator)
                if len(chosen) == limit:
                    break
            except StopIteration:
                pass
        iterators = remaining
    return list(dict.fromkeys(chosen))[:limit], True


def construct(positions, gold, predict, max_states=256, beam=16,
              two_round_limit=128, successor_limit=64, on_state=None):
    """predict(visible_positions) returns full-canvas raw tokens/confidences.

Small targets are exhaustive. Large targets test up to128 first actions before
bounded search to five rounds. Limit flags distinguish absence of a witness
from a proof of non-reachability within a particular round budget.
"""
    size = len(positions)
    assert size in (5, 15) or size <= 5  # Small toy graphs exercise the semantics.
    full = (1 << size)-1
    cache, paths = {}, {0: []}
    witnesses, traces = [], []
    pruned = False
    max_visible = 0

    def evaluate(mask):
        nonlocal max_visible
        if mask in cache:
            return cache[mask]
        if len(cache) >= max_states:
            return None
        visible = [positions[i] for i in bits(mask, size)]
        tokens, confidence = predict(visible)
        correct = [i for i in range(size) if not (mask >> i & 1)
                   and tokens[positions[i]] == gold[positions[i]]]
        available = sum(1 << i for i in correct)
        entry = dict(mask=mask, visible=visible,
                     correct_positions=[positions[i] for i in correct],
                     predictions=[tokens[p] for p in positions],
                     confidence=[confidence[p] for p in positions], available=available)
        cache[mask] = entry
        traces.append(entry)
        max_visible = max(max_visible, mask.bit_count())
        if on_state:
            on_state(len(cache), len(paths[mask]), mask.bit_count())
        if (mask | available) == full:
            witness = paths[mask] + [[positions[i] for i in bits(available, size)]]
            witnesses.append(witness)
        return entry

    root = evaluate(0)
    if witnesses:
        return finish(size, witnesses, traces, {1: True, 2: True, 5: True}, False, size)
    if not root['available']:
        return finish(size, [], traces, {1: True, 2: True, 5: True}, False, 0)

    if size <= 5:
        frontier = [0]
        complete = True
        for depth in range(5):
            next_frontier = []
            for mask in frontier:
                item = evaluate(mask)
                if item is None:
                    complete = False
                    continue
                if witnesses:
                    # Breadth-first search: the first witness is globally shortest.
                    return finish(size, witnesses, traces, {1: True, 2: True, 5: True}, False, size)
                for action in subsets(item['available'], size)[0]:
                    child = mask | action
                    if child not in paths:
                        paths[child] = paths[mask] + [[positions[i] for i in bits(action, size)]]
                        next_frontier.append(child)
            frontier = next_frontier
            if not frontier:
                break
        return finish(size, witnesses, traces, {1: True, 2: complete, 5: complete}, not complete, max_visible)

    # Depth one states settle all two-round possibilities if none were pruned.
    first_actions, first_pruned = subsets(root['available'], size, two_round_limit)
    pruned |= first_pruned
    frontier = []
    for action in first_actions:
        paths[action] = [[positions[i] for i in bits(action, size)]]
        item = evaluate(action)
        if item is None:
            pruned = first_pruned = True
            break
        frontier.append(action)
        if witnesses:
            return finish(size, witnesses, traces, {1: True, 2: True, 5: True}, pruned, size)

    # Keep all tested first-round alternatives when forming depth-two states;
    # subsequent frontiers use a beam. Cache each distinct visible state once.
    for depth in range(2, 5):
        choices = {}
        for mask in frontier:
            item = cache[mask]
            actions, cut = subsets(item['available'], size, successor_limit)
            pruned |= cut
            for action in actions:
                child = mask | action
                if child in paths:
                    continue
                path = paths[mask] + [[positions[i] for i in bits(action, size)]]
                # Confidence only breaks ties; it is not a success certificate.
                quality = sum(item['confidence'][i] for i in bits(action, size))
                rank = (child.bit_count(), quality, -child)
                if child not in choices or rank > choices[child][0]:
                    choices[child] = (rank, path)
        ranked = sorted(choices, key=lambda child: choices[child][0], reverse=True)
        if len(ranked) > beam:
            pruned = True
        frontier = []
        for child in ranked[:beam]:
            paths[child] = choices[child][1]
            item = evaluate(child)
            if item is None:
                pruned = True
                break
            frontier.append(child)
            if witnesses:
                return finish(size, witnesses, traces,
                              {1: True, 2: not first_pruned, 5: True}, pruned, size)
        if not frontier:
            break
    return finish(size, witnesses, traces,
                  {1: True, 2: not first_pruned, 5: not pruned}, pruned, max_visible)


def finish(size, witnesses, traces, resolved, pruned, max_visible):
    witness = min(witnesses, key=len) if witnesses else None
    depth = len(witness) if witness else None
    budgets = {}
    for budget in [5, 2, 1]:
        found = depth is not None and depth <= budget
        budgets[str(budget)] = dict(budget=budget, witness_found=found,
            status='witness_found' if found else
                   'not_reachable_within_budget' if resolved[budget] else 'unresolved_search_limit',
            actual_rounds=depth if found else None,
            witness=witness if found else None,
            proof_scope='This fixed scaffold, exact-gold raw-argmax actions, arbitrary simultaneous subsets; no helpers.')
    return dict(scaffold_size=size, budgets=budgets, best_witness=witness,
                best_rounds=depth, evaluated_states=len(traces), states=traces,
                search_pruned=pruned, maximum_reached=max_visible,
                interpretation='Gold-assisted position/order feasibility; not a learned selector or end-to-end policy.')
