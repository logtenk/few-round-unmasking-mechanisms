"""Six paired scaffold diagnostics under the frozen native checkpoint600."""
import fcntl
import importlib.metadata
import os
from pathlib import Path
import random
import threading
import time
import traceback
import numpy as np
import torch
from common import ROOT, CFG, read, write, sha
from model import Policy
from native import predictions, generate
from grader import score
from discovery import discover
from construction import construct

ART = ROOT/'artifacts'
progress = dict(selected_update=600,optimizer_updates=0,expected_cases=6,expected_conditions=36)


def beat(**kw):
    progress.update(kw,epoch=time.time())
    write(ART/'progress.json',progress)


def response_record(model,row,state,rounds,seconds):
    boundary = next((i for i,t in enumerate(state) if t in CFG['stop_token_ids']),CFG['canvas'])
    text = model.tokenizer.decode(state[:boundary],skip_special_tokens=True)
    for r in rounds:
        r['useful_content_writes'] = sum(p < boundary and t not in CFG['stop_token_ids']+[CFG['mask_token_id']]
                                          for p,t in zip(r['positions'],r['tokens']))
    return dict(response=text,state=state,response_tokens=boundary,
        total_rounds=len(rounds),total_seconds=seconds,rounds=rounds,
        grade=score(row,text),exact=state[:len(row['gold_tokens'])] == row['gold_tokens'],
        truncated=boundary==CFG['canvas'],remaining_masks_before_stop=state[:boundary].count(CFG['mask_token_id']),
        remaining_masks_canvas=state.count(CFG['mask_token_id']),
        timing='Warmed model; full256 canvas; duplicated batch2; TF32 off; gold-assisted witness replay is not selector latency.')


def trace(number,positions,tokens,state,seconds):
    return dict(number=number,positions=positions,tokens=tokens,batch_size=len(positions),
                seconds=seconds,revealed_after=sum(t!=CFG['mask_token_id'] for t in state),
                content_revealed_after=sum(t not in CFG['stop_token_ids']+[CFG['mask_token_id']] for t in state))


def complete(model,row,initial,round_budget):
    """Use ONLY the visible state's EOS to restrict useful writes, never gold length."""
    state = initial.copy()
    records = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(round_budget):
        boundary = next((i for i,t in enumerate(state) if t in CFG['stop_token_ids']),CFG['canvas'])
        candidates = [p for p in range(boundary) if state[p] == CFG['mask_token_id']]
        if not candidates:
            break
        count = (len(candidates)+round_budget-step-1)//(round_budget-step)
        tick = time.perf_counter()
        tokens,confidence = predictions(model,row['prompt_ids'],state)
        chosen = sorted(candidates,key=lambda p:(-confidence[p],p))[:count]
        values = [tokens[p] for p in chosen]
        for p,t in zip(chosen,values):
            state[p] = t
        torch.cuda.synchronize()
        records.append(trace(step+1,chosen,values,state,time.perf_counter()-tick))
    torch.cuda.synchronize()
    result = response_record(model,row,state,records,time.perf_counter()-start)
    result.update(completion_budget=round_budget,initial_positions=[p for p,t in enumerate(initial) if t!=CFG['mask_token_id']],
                  completion_rule=CFG['completion_semantics'])
    return result


def replay(model,row,witness):
    state = [CFG['mask_token_id']]*CFG['canvas']
    records = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for batch in witness:
        tick = time.perf_counter()
        assert batch and len(set(batch))==len(batch) and all(state[p]==CFG['mask_token_id'] for p in batch)
        tokens,_ = predictions(model,row['prompt_ids'],state)
        values = [tokens[p] for p in batch]
        correct = all(t==row['gold_tokens'][p] for p,t in zip(batch,values))
        # Write actual predictions, including in a failed reproducibility replay.
        for p,t in zip(batch,values):
            state[p] = t
        torch.cuda.synchronize()
        records.append(trace(len(records)+1,batch,values,state,time.perf_counter()-tick))
        if not correct:
            return dict(verified=False,state=state,rounds=records,seconds=time.perf_counter()-start,
                        error='Raw predictions differed from the cached construction witness')
    assert state[row['content_length']]==CFG['eos_token_id']
    return dict(verified=True,state=state,rounds=records,seconds=time.perf_counter()-start)


def diagnose(model,row,discovery,cache):
    target = discovery['target']
    if discovery['status']!='scaffold_found':
        return dict(size=target,discovery=discovery,status='scaffold_not_found',
            budgets={str(b):dict(budget=b,status='scaffold_not_found',witness_found=False,
                reason=discovery['status'],interpretation='No tested exact-size scaffold; not a proof of construction impossibility.')
                     for b in CFG['construction_round_budgets']})
    positions = discovery['positions']
    assert len(positions)==target and row['content_length'] in positions
    start = time.perf_counter()
    misses = 0

    def predict(visible):
        nonlocal misses
        key = tuple(sorted(visible))
        if key not in cache:
            state = [row['gold_tokens'][p] if p in key else CFG['mask_token_id'] for p in range(CFG['canvas'])]
            cache[key] = predictions(model,row['prompt_ids'],state)
            misses += 1
        return cache[key]

    construction = construct(positions,row['gold_tokens'],predict,
        max_states=CFG['construction_unique_states'],beam=CFG['construction_beam_width'],
        two_round_limit=CFG['construction_two_round_state_limit'],successor_limit=CFG['construction_successors_per_state'],
        on_state=lambda n,d,v:beat(phase='construction_search',id=row['id'],scaffold_size=target,
                                 construction_states=n,construction_depth=d,construction_visible=v))
    construction.update(search_seconds=time.perf_counter()-start,new_prediction_forwards=misses)
    write(ART/'construction'/f'{row["id"]}-S{target}.json',construction)
    seed = [row['gold_tokens'][p] if p in positions else CFG['mask_token_id'] for p in range(CFG['canvas'])]
    verified = None
    if construction['best_witness']:
        beat(phase='construction_replay',id=row['id'],scaffold_size=target)
        verified = replay(model,row,construction['best_witness'])
        if verified['verified']:
            assert verified['state']==seed
            seed = verified['state']
    completions = []
    for rounds in CFG['completion_rounds']:
        beat(phase='scaffold_completion',id=row['id'],scaffold_size=target,completion_rounds=rounds)
        result = complete(model,row,seed,rounds)
        result.update(seed_source='replayed_predicted_scaffold' if verified and verified['verified'] else 'supplied_gold_scaffold',
                      oracle_positions=True,selector_trained=False)
        completions.append(result)
    return dict(size=target,discovery=discovery,status='evaluated',positions=positions,
                tokens=[row['gold_tokens'][p] for p in positions],
                token_text=[model.tokenizer.decode([row['gold_tokens'][p]]) for p in positions],
                construction=construction,budgets=construction['budgets'],replay=verified,completions=completions)


def main():
    ART.mkdir(exist_ok=True)
    lock = (ART/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if read(ART/'complete.json'):
        return
    stop = threading.Event()
    def pulse():
        while not stop.wait(15):
            write(ART/'alive.json',dict(epoch=time.time(),pid=os.getpid(),phase=progress.get('phase')))
    threading.Thread(target=pulse,daemon=True).start()
    beat(phase='verifying_frozen_model')
    for name,digest in read(ROOT/'ops/registered.json')['hashes'].items():
        assert sha(ROOT/name)==digest,name
    adapter = Path(CFG['adapter_directory'])
    assert sha(adapter/'adapter.safetensors')==CFG['selected_adapter_sha256']
    base = Path(CFG['model_cache'])
    for entry in read(ROOT/'ops/model_manifest.json')['files']:
        assert (base/entry['path']).stat().st_size==entry['bytes']
        assert sha(base/entry['path'])==entry['sha256'],entry['path']
    assert torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory>=30*1024**3
    assert torch.__version__.split('+')[0]=='2.8.0'
    write(ART/'hardware.json',dict(gpu=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),
        vram_bytes=torch.cuda.get_device_properties(0).total_memory,torch=torch.__version__,cuda=torch.version.cuda,
        packages={n:importlib.metadata.version(n) for n in ['transformers','huggingface-hub','tokenizers','accelerate','safetensors','numpy']},
        adapter_sha256=CFG['selected_adapter_sha256'],models_sha256_verified=True,pod=read(ROOT/'ops/pod.json')['id']))
    random.seed(CFG['seed']);np.random.seed(CFG['seed']);torch.manual_seed(CFG['seed']);torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows = read(ROOT/'data/pilot.json')
    assert len(rows)==6 and [sum(r['num_cities']==n for r in rows) for n in [3,4,5]]==[2]*3
    beat(phase='loading_frozen_model')
    model = Policy();model.load_adapter(adapter);model.enabled(True);model.train(False)
    beat(phase='warming_model')
    for row in rows[:3]:
        predictions(model,row['prompt_ids'],[CFG['mask_token_id']]*CFG['canvas'])
    # Verify the cropped engine's full-width equivalence before locality search.
    row = rows[-1]
    state = row['gold_tokens']+[CFG['mask_token_id']]*(CFG['canvas']-len(row['gold_tokens']))
    c = [dict(position=1,read=[0,CFG['canvas']])]
    a = model.singleton_batch(row['prompt_ids'],state,c,'local')[0]
    b = model.singleton_batch(row['prompt_ids'],state,c,'global')[0]
    assert torch.equal(a,b)
    write(ART/'numerical_checks.json',dict(full_width_local_global_exact=True,epoch=time.time()))
    records = {}
    for row in rows:
        path = ART/'cases'/f'{row["id"]}.json'
        record = read(path) or dict(id=row['id'],num_cities=row['num_cities'],prompt_sha256=row['prompt_sha256'],
            gold_length=len(row['gold_tokens']),native={},boundary_only=[],scaffolds={},status='running')
        for option in CFG['native_options']:
            if option['name'] not in record['native']:
                beat(phase='native_controls',id=row['id'],option=option['name'])
                result = generate(model,row['prompt_ids'],option)
                result.update(grade=score(row,result['response']),
                              exact=result['state'][:len(row['gold_tokens'])]==row['gold_tokens'])
                record['native'][option['name']] = result
                write(path,record)
        if not record['boundary_only']:
            seed = [CFG['mask_token_id']]*CFG['canvas']
            seed[row['content_length']] = CFG['eos_token_id']
            for rounds in CFG['completion_rounds']:
                beat(phase='boundary_only_control',id=row['id'],completion_rounds=rounds)
                record['boundary_only'].append(complete(model,row,seed,rounds))
                write(path,record)
        records[row['id']] = record
    for case_number,row in enumerate(rows,1):
        record = records[row['id']]
        path = ART/'cases'/f'{row["id"]}.json'
        initial = list(range(len(row['gold_tokens'])))
        cache = {}
        for target in CFG['scaffold_sizes']:
            beat(phase='preparing_discovery',id=row['id'],case_number=case_number,scaffold_size=target)
            if str(target) not in record['scaffolds']:
                found = discover(model,row,initial,target,ART/'discovery'/f'{row["id"]}-S{target}.json',beat)
                record['scaffolds'][str(target)] = diagnose(model,row,found,cache)
                write(path,record)
            initial = record['scaffolds'][str(target)]['discovery']['positions']
        record.update(status='complete',epoch=time.time())
        write(path,record)
        beat(phase='case_complete',id=row['id'],cases_done=case_number,conditions_done=case_number*6)
        print('CASE_COMPLETE',row['id'],{s:r['status'] for s,r in record['scaffolds'].items()},flush=True)
    manifest = {str(p.relative_to(ART)):sha(p) for p in sorted((ART/'cases').glob('*.json'))}
    write(ART/'case_manifest.json',dict(hashes=manifest,adapter_sha256=CFG['selected_adapter_sha256']))
    write(ART/'complete.json',dict(complete=True,cases=6,conditions=36,optimizer_updates=0,
        official_test_performed=False,selector_training_performed=False,epoch=time.time(),
        adapter_sha256=CFG['selected_adapter_sha256'],scope='Bounded gold-assisted diagnostics, not learned end-to-end evaluation'))
    beat(phase='complete',cases_done=6,conditions_done=36)
    stop.set()


if __name__=='__main__':
    try:
        main()
    except BaseException:
        write(ART/'failure.json',dict(epoch=time.time(),phase=progress.get('phase'),error=traceback.format_exc()))
        raise
