"""Resumable locality noising with no wall-time cutoff; EOS is preserved."""
import time
from common import CFG, read, write
from engine import divergence
from geometry import neighborhood, compatible, pack, canvas_state, cache_key, qualifies, worst_violation


def singleton(model, prompt, state, candidates, kind):
    specs = []
    for c in candidates:
        s = state.copy()
        s[c['position']] = CFG['mask_token_id']
        specs.append(dict(state=s, indices=[c['position']],
                          read=c['read'] if kind == 'local' else [0, CFG['canvas']]))
    return [x[0] for x in model.predict_batch(prompt, specs, kind,
                                            temperature=CFG['discovery_temperature'])]


def discover(model, row, initial, target, path, beat):
    gold = row['gold_tokens']
    prior = read(path)
    record = prior or dict(id=row['id'],num_cities=row['num_cities'],target=target,K=target,
                  initial_positions=sorted(initial),sweeps=[],status='running',
                  temperature=CFG['discovery_temperature'],distribution='MASK banned; EOS/EOT retained',
                  probability_floor=CFG['gold_probability_floor'],kl_threshold=CFG['kl_threshold'],
                  positions=sorted(initial),actual_size=len(initial),seconds=0.,current_run_seconds=0.)
    validate_resume(record,row,target)
    if record['status'] in ['scaffold_found','threshold_stalled','joint_threshold_stalled']:
        return record
    revealed = set(record['positions'])
    previous_seconds = record.get('seconds',0.)
    previous_current_seconds = record.get('current_run_seconds',0.)
    record['status'] = 'running'
    record['time_limit_seconds'] = None
    record['resume_count'] = record.get('resume_count',0)+bool(prior)
    cache = {}
    start = time.perf_counter()

    def save():
        record.update(positions=sorted(revealed),actual_size=len(revealed),
                      seconds=previous_seconds+time.perf_counter()-start,
                      current_run_seconds=previous_current_seconds+time.perf_counter()-start,epoch=time.time())
        write(path,record)

    def progress(phase, **kw):
        beat(phase='discovery_'+phase,id=row['id'],scaffold_size=target,
             revealed=len(revealed),sweep=len(record['sweeps'])+1,**kw)

    save()
    try:
        while len(revealed) > target:
            progress('local')
            tick = time.perf_counter()
            state = canvas_state(gold,revealed,CFG['canvas'],CFG['mask_token_id'])
            candidates = [dict(position=p,**neighborhood(revealed,p,target,CFG['canvas']))
                          for p in sorted(revealed-{len(gold)-1})]
            missing = []
            for c in candidates:
                c['key'] = cache_key(c['position'],c['read'],state,CFG['mask_token_id'])
                if cache.get(c['position'],{}).get('key') != c['key']:
                    missing.append(c)
            for offset in range(0,len(missing),CFG['batch_size']):
                progress('local',candidate_done=offset,candidate_total=len(missing))
                batch = missing[offset:offset+CFG['batch_size']]
                for c,lp in zip(batch,singleton(model,row['prompt_ids'],state,batch,'local')):
                    p = lp[gold[c['position']]].exp().item()
                    cache[c['position']] = dict(key=c['key'],p=p,lp=lp if p>=CFG['gold_probability_floor'] else None)
            local_ok = []
            for c in candidates:
                c['local_gold_probability'] = cache[c['position']]['p']
                if c['local_gold_probability'] >= CFG['gold_probability_floor']:
                    local_ok.append(c)
            qualified = []
            audit = []
            for offset in range(0,len(local_ok),CFG['batch_size']):
                progress('global',candidate_done=offset,candidate_total=len(local_ok))
                batch = local_ok[offset:offset+CFG['batch_size']]
                for c,lp in zip(batch,singleton(model,row['prompt_ids'],state,batch,'global')):
                    c['singleton_global_gold_probability'] = lp[gold[c['position']]].exp().item()
                    c['singleton_kl'] = divergence(lp,cache[c['position']]['lp'])
                    audit.append({k:v for k,v in c.items() if k!='key'})
                    if qualifies(c,CFG['gold_probability_floor'],CFG['kl_threshold']):
                        qualified.append(c)
            if not qualified:
                record.update(status='threshold_stalled',last_candidates=audit,
                              locally_rejected=[dict(position=c['position'],p=c['local_gold_probability'])
                                                for c in candidates if c not in local_ok])
                break
            excluded,repairs = set(),[]
            batch = pack(qualified)
            while batch:
                progress('joint_verification')
                positions = [c['position'] for c in batch]
                assert len(revealed)-len(positions) >= target
                joint = state.copy()
                for p in positions:
                    joint[p] = CFG['mask_token_id']
                distributions = model.predict_batch(row['prompt_ids'],
                    [dict(state=joint,indices=positions,read=[0,CFG['canvas']])],
                    'global',temperature=CFG['discovery_temperature'])[0]
                actions = []
                for c,lp in zip(batch,distributions):
                    p = c['position']
                    assert all(compatible(c,o) for o in batch if o is not c)
                    assert set(c['neighbors']) <= revealed-set(positions)
                    assert cache_key(p,c['read'],joint,CFG['mask_token_id']) == cache[p]['key']
                    actions.append(dict(position=p,read=c['read'],neighbors=c['neighbors'],
                        local_gold_probability=cache[p]['p'],global_gold_probability=lp[gold[p]].exp().item(),
                        kl=divergence(lp,cache[p]['lp']),singleton_kl=c['singleton_kl']))
                bad = worst_violation(actions,CFG['gold_probability_floor'],CFG['kl_threshold'])
                if bad is None:
                    break
                repairs.append(dict(tested_positions=positions,excluded=bad))
                excluded.add(bad['position'])
                batch = pack([c for c in qualified if c['position'] not in excluded])
            if not batch:
                record.update(status='joint_threshold_stalled',repairs=repairs)
                break
            before = len(revealed)
            revealed.difference_update(positions)
            for p in positions:
                cache.pop(p,None)
            record['sweeps'].append(dict(number=len(record['sweeps'])+1,
                revealed_before=before,revealed_after=len(revealed),positions=positions,
                actions=actions,repairs=repairs,local_cache_hits=len(candidates)-len(missing),
                candidates=audit,seconds=time.perf_counter()-tick))
            save()
        if len(revealed) == target:
            record['status'] = 'scaffold_found'
    except BaseException:
        record['status'] = 'interrupted'
        save()
        raise
    assert len(gold)-1 in revealed
    save()
    return record


def validate_resume(record,row,target):
    assert record['id']==row['id'] and record['target']==target and record['K']==target
    assert record['temperature']==CFG['discovery_temperature']
    assert record['probability_floor']==CFG['gold_probability_floor'] and record['kl_threshold']==CFG['kl_threshold']
    visible=set(record['initial_positions']);eos=len(row['gold_tokens'])-1
    assert visible==set(range(len(row['gold_tokens']))) and eos in visible
    for sweep in record['sweeps']:
        positions=sweep['positions']
        assert len(visible)==sweep['revealed_before'] and positions and len(set(positions))==len(positions)
        assert set(positions)<=visible and eos not in positions
        visible.difference_update(positions)
        assert len(visible)==sweep['revealed_after'] and len(visible)>=target
    assert visible==set(record['positions']) and len(visible)==record['actual_size']
