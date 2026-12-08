"""Collect one fixed TRAIN shard; freeze the token model and retain failures."""
import fcntl
import importlib.metadata
import os
from pathlib import Path
import threading
import time
import traceback
import torch
from common import ROOT, CFG, read, write, sha
from model import Policy
from native import predictions
from discovery import discover
from construction import construct
from pilot_runtime import replay, complete
from numerical import checks
from features import numerical_checks, save_trajectory

ART=ROOT/'artifacts'
progress=dict(expected_cases=20,worker=CFG['worker'],selected_update=600,optimizer_updates=0)


def beat(**kw):
    progress.update(kw,epoch=time.time(),pid=os.getpid())
    write(ART/'progress.json',progress)


def main():
    ART.mkdir(exist_ok=True)
    lock=(ART/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if read(ART/'complete.json'):return
    stopped=threading.Event()
    def pulse():
        while not stopped.wait(15):
            write(ART/'alive.json',dict(epoch=time.time(),pid=os.getpid(),phase=progress.get('phase')))
    threading.Thread(target=pulse,daemon=True).start()
    beat(phase='verifying_inputs',cases_done=0)
    for name,digest in read(ROOT/'ops/registered.json')['hashes'].items():
        assert sha(ROOT/name)==digest,name
    adapter=Path(CFG['adapter_directory'])
    assert sha(adapter/'adapter.safetensors')==CFG['selected_adapter_sha256']
    for entry in read(ROOT/'ops/model_manifest.json')['files']:
        p=Path(CFG['model_cache'])/entry['path']
        assert p.stat().st_size==entry['bytes'] and sha(p)==entry['sha256'],entry['path']
    assert torch.__version__.split('+')[0]=='2.8.0'
    assert torch.cuda.get_device_properties(0).total_memory>=30*1024**3
    torch.set_num_threads(8);torch.manual_seed(CFG['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=read(ROOT/'data/cases.json')
    assert len(rows)==20 and [sum(r['num_cities']==n for r in rows) for n in [3,4,5]]==[4,8,8]
    assert all(r['split']=='train' for r in rows)
    write(ART/'hardware.json',dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
        vram_bytes=torch.cuda.get_device_properties(0).total_memory,adapter_sha256=CFG['selected_adapter_sha256'],
        pod=read(ROOT/'ops/pod.json')['id'],worker=CFG['worker'],
        packages={n:importlib.metadata.version(n) for n in ['transformers','huggingface-hub','tokenizers','accelerate','safetensors','numpy']}))
    beat(phase='loading_model')
    model=Policy();model.load_adapter(adapter);model.enabled(True);model.train(False)
    beat(phase='numerical_checks')
    probe=max(rows,key=lambda r:len(r['prompt_ids']))
    write(ART/'numerical_checks.json',checks(model,probe))
    write(ART/'feature_checks.json',numerical_checks(model,probe))
    finished=0
    for row in rows:
        cid=row['id'];path=ART/'cases'/f'{cid}.json'
        record=read(path) or dict(id=cid,num_cities=row['num_cities'],prompt_sha256=row['prompt_sha256'],
            gold_length=len(row['gold_tokens']),status='running',worker=CFG['worker'],
            pod=read(ROOT/'ops/pod.json')['id'],training_eligible=False)
        if record['status']=='complete':finished+=1;continue
        beat(phase='preparing_case',id=cid,num_cities=row['num_cities'],cases_done=finished,
             case_started_epoch=time.time(),scaffold_size=15)
        write(path,record)
        found=discover(model,row,list(range(len(row['gold_tokens']))),15,ART/'discovery'/f'{cid}-S15.json',beat)
        record['discovery']={k:found[k] for k in ['status','actual_size','positions','seconds']}
        write(path,record)
        if found['status']=='scaffold_found':
            positions=found['positions'];assert len(positions)==15 and row['content_length'] in positions
            cachepath=ART/'predictions'/f'{cid}.json'
            cache={tuple(v['visible']):v for v in read(cachepath,[])}
            def predict(visible):
                key=tuple(sorted(visible))
                if key not in cache:
                    state=[row['gold_tokens'][p] if p in key else CFG['mask_token_id'] for p in range(CFG['canvas'])]
                    tokens,confidence=predictions(model,row['prompt_ids'],state)
                    cache[key]=dict(visible=list(key),tokens=tokens,confidence=confidence)
                    write(cachepath,list(cache.values()))
                return cache[key]['tokens'],cache[key]['confidence']
            if 'construction' not in record:
                beat(phase='construction_search',id=cid)
                tick=time.perf_counter();prior=len(cache)
                construction=construct(positions,row['gold_tokens'],predict,
                    max_states=CFG['construction_unique_states'],beam=CFG['construction_beam_width'],
                    two_round_limit=CFG['construction_two_round_state_limit'],successor_limit=CFG['construction_successors_per_state'],
                    on_state=lambda n,d,v:beat(phase='construction_search',construction_states=n,construction_depth=d,construction_visible=v))
                construction.update(search_seconds=time.perf_counter()-tick,new_prediction_forwards=len(cache)-prior)
                record['construction']=construction
                write(ART/'construction'/f'{cid}-S15.json',construction);write(path,record)
            witness=record['construction']['best_witness']
            seed=[row['gold_tokens'][p] if p in positions else CFG['mask_token_id'] for p in range(CFG['canvas'])]
            if witness:
                assert 1<=len(witness)<=5
                if 'replay' not in record:
                    beat(phase='construction_replay')
                    record['replay']=replay(model,row,witness)
                    assert record['replay']['verified'] and record['replay']['state']==seed
                    record['eos_round']=next(i+1 for i,b in enumerate(witness) if row['content_length'] in b)
                    write(path,record)
                if 'features' not in record:
                    beat(phase='selector_feature_capture')
                    record['features']=save_trajectory(model,row,witness,seed,ART/'features'/f'{cid}.safetensors')
                    write(path,record)
            if 'completion' not in record:
                beat(phase='scaffold_completion')
                record['completion']=complete(model,row,seed,1)
                record['completion'].update(seed_source='replayed_predicted_scaffold' if witness else 'supplied_gold_scaffold',
                                            oracle_positions=True,selector_trained=False)
                write(path,record)
            record['training_eligible']=bool(witness and record['replay']['verified'] and
                record['features']['replay_verified'] and record['completion']['exact'] and record['completion']['grade']['legacy_correct'])
        record.update(status='complete',epoch=time.time())
        write(path,record);finished+=1
        beat(phase='case_complete',cases_done=finished)
        print('CASE_COMPLETE',cid,found['status'],record.get('construction',{}).get('best_rounds'),record['training_eligible'],flush=True)
    hashes={str(p.relative_to(ART)):sha(p) for part in ['cases','features','discovery','construction','predictions']
            for p in sorted((ART/part).glob('*')) if p.is_file() and '.tmp' not in p.name}
    write(ART/'case_manifest.json',dict(hashes=hashes,adapter_sha256=CFG['selected_adapter_sha256']))
    eligible=sum(read(ART/'cases'/f'{r["id"]}.json')['training_eligible'] for r in rows)
    write(ART/'complete.json',dict(complete=True,cases=20,worker=CFG['worker'],training_eligible=eligible,
        optimizer_updates=0,official_test_performed=False,selector_training_performed=False,
        discovery_time_limit=None,epoch=time.time(),adapter_sha256=CFG['selected_adapter_sha256']))
    beat(phase='complete',cases_done=20)
    stopped.set()


if __name__=='__main__':
    try:main()
    except BaseException:
        write(ART/'failure.json',dict(epoch=time.time(),phase=progress.get('phase'),error=traceback.format_exc()))
        raise
