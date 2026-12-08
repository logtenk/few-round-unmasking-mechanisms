"""Re-check the headline claims from saved records. Standard library only; no GPU or model.

    python verify/verify_results.py

Checks:
  1. All 360 one-round scaffold completions: 15 visible tokens, one completion forward,
     replayed writes reproduce the exact reference, and both graders pass.
  2. All 1,800 few-round generation records regrade to the saved scores and aggregates.
  3. The three demo discovery traces obey the deletion acceptance rule.
  4. Headline numbers quoted in README.md match the results tables.
  5. Cross-model study: the 1,000 per-state scores re-aggregate to results/crossmodel_completion.csv,
     agree with the independent audit, and give the README's headline counts.
  6. Every file matches MANIFEST.sha256.
"""
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src' / 'grading'))
from grader import score  # noqa: E402

MASK, EOS = 126336, 126081


def rows(rel):
    with (ROOT / rel).open() as f:
        return list(csv.DictReader(f))


def check_one_round():
    proofs = json.loads((ROOT / 'data/one_round/one_round_cases.json').read_text())
    assert len(proofs) == len({r['id'] for r in proofs}) == 360
    cities, constructed = collections.Counter(), collections.Counter()
    for r in proofs:
        c, pos, gold = r['completion'], r['scaffold_positions'], r['gold_tokens']
        state = r['initial_state'].copy()
        assert r['split'] == 'train' and len(state) == 256 and len(set(pos)) == 15
        assert gold[-1] == EOS and r['content_length'] == len(gold) - 1
        assert [i for i, t in enumerate(state) if t != MASK] == pos
        assert state == [gold[p] if p in pos else MASK for p in range(256)]
        assert c['total_rounds'] == len(c['rounds']) == c['completion_budget'] == 1
        step = c['rounds'][0]
        assert set(step['positions']) == set(range(r['content_length'])) - set(pos)
        for p, t in zip(step['positions'], step['tokens']):
            assert state[p] == MASK
            state[p] = t
        assert state == c['state'] and state[:len(gold)] == gold
        assert c['exact'] and c['response'] == r['reference_solution']
        assert json.loads(json.dumps(score(r, c['response']))) == c['grade']
        assert c['grade']['correct'] and c['grade']['legacy_correct']
        cities[r['num_cities']] += 1
        constructed[r['num_cities']] += r['construction_verified']
    assert cities == {3: 72, 4: 144, 5: 144} and constructed == {3: 71, 4: 141, 5: 120}
    return 360


def check_budget():
    val = {r['id']: r for r in json.loads((ROOT / 'data/budget/validation_cases.json').read_text())}
    assert len(val) == 150
    records = [json.loads(l) for l in (ROOT / 'data/budget/budget_cases.jsonl').read_text().splitlines()]
    assert len(records) == 1800
    grouped = collections.defaultdict(dict)
    for r in records:
        row = val[r['id']]
        grade = score(row, r['response'])
        assert grade['legacy_correct'] == r['published_correct']
        assert grade['correct'] == r['reference_audit_correct']
        grouped[(r['model'], r['rounds'])][r['id']] = r
    results = json.loads((ROOT / 'data/budget/budget_results.json').read_text())
    for b in results['budgets']:
        for model, key in [('native600', 'native'), ('content1200', 'content')]:
            rs = grouped[(model, b['rounds'])]
            assert set(rs) == set(val)
            assert sum(r['published_correct'] for r in rs.values()) == b[key]['published_correct']
            assert sum(r['reference_audit_correct'] for r in rs.values()) == b[key]['audit_correct']
    return len(records)


def check_demo():
    for d in json.loads((ROOT / 'data/demo_cases.json').read_text()):
        visible = set(d['discovery']['initial_positions'])
        for s in d['discovery']['sweeps']:
            assert len(visible) == s['revealed_before']
            visible.difference_update(s['positions'])
            assert len(visible) == s['revealed_after']
            for a in s['actions']:
                assert min(a['local_gold_probability'], a['global_gold_probability']) >= .8 and a['kl'] <= .05
        assert sorted(visible) == d['scaffold_positions']
    return 3


def check_headlines():
    sweep = {(r['model'], r['city'], r['pool'], r['placement'], r['k']): int(r['strict'])
             for r in rows('results/gold_anchor_sweep.csv')}
    assert sweep[('native600', '0', 'plan', 'random', '14')] == 148
    assert sweep[('native600', '0', 'none', 'none', '0')] == 17
    assert sweep[('native600', '5', 'template', 'random', '14')] == 11
    states = {(r['model'], r['state'], r['city']): int(r['published'])
              for r in rows('results/one_forward_by_reveal_state.csv')}
    assert states[('native600', 'scaffold14_gold', '0')] == 24
    assert states[('native600', 'random14_gold', '0')] == 21
    assert states[('native600', 'random14_model', '0')] == 10
    hints = {(r['model'], r['hint'], r['rounds'], r['city']): int(r['strict']) for r in rows('results/plan_hints.csv')}
    assert hints[('native600', 'H2', '1', '0')] == 58 and hints[('native600', 'H2', '4', '0')] == 146
    gap = {(r['model'], r['rounds'], r['grader'], r['city']): (int(r['oracle_correct']), int(r['practical_correct']))
           for r in rows('results/oracle_vs_practical.csv')}
    assert gap[('native600', '2', 'strict', '0')] == (115, 19)
    assert gap[('uniform1200', '2', 'strict', '0')] == (125, 69)
    four = {(r['decoder'], r['model'], r['rounds']): int(r['published_correct'])
            for r in rows('results/four_model_budget.csv')}
    assert [four[('standard', m, '2')] for m in ['native600', 'content1200', 'uniform1200', 'scaffoldonly1200']] \
        == [25, 58, 68, 48]
    return True


def check_crossmodel():
    per = rows('data/crossmodel/per_state.csv')
    assert len(per) == 1000
    agg = collections.defaultdict(lambda: [0, 0, 0])
    for r in per:
        g = agg[(r['model'], r['task'], r['condition'])]
        g[0] += 1; g[1] += int(r['exact']); g[2] += int(r['task_correct'])
    table = {(r['model'], r['task'], r['condition']): [int(r['n']), int(r['exact']), int(r['task_correct'])]
             for r in rows('results/crossmodel_completion.csv')}
    assert {k: list(v) for k, v in agg.items()} == table and len(table) == 20
    audit = json.loads((ROOT / 'data/crossmodel/independent_audit.json').read_text())
    assert audit['states'] == 1000 and not audit['exact_disagreements_vs_reported']
    assert all(audit['exact'][f'{m}/{t}/{c}'] == v[1] for (m, t, c), v in table.items())
    assert len(audit['math_disagreements_vs_reported']) == 1   # disclosed in docs/results.md section 10
    B = {(m, t): v[1] for (m, t, c), v in table.items() if c == 'B_scaffold'}
    assert [B[k] for k in [('llada_native600', 'trip'), ('llada_base', 'trip'), ('dream_void', 'trip'),
                           ('dream_void', 'math'), ('llada_base', 'math')]] == [50, 17, 28, 33, 23]
    return len(per)


def check_manifest():
    n = 0
    for line in (ROOT / 'MANIFEST.sha256').read_text().splitlines():
        sha, rel = line.split('  ', 1)
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == sha, rel
        n += 1
    return n


if __name__ == '__main__':
    out = dict(one_round_cases=check_one_round(), generation_records_regraded=check_budget(),
               demo_traces=check_demo(), headline_numbers=check_headlines(),
               crossmodel_states=check_crossmodel(), files_hashed=check_manifest())
    print(json.dumps(out, indent=2))
    print('All checks passed.')
