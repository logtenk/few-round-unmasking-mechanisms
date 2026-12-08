"""Deterministic full batches; every example appears once in each shuffled pass."""
import math,random
def batches(train,cfg):
    stream=[];epoch=0;needed=cfg['max_updates']*cfg['effective_batch_size']
    while len(stream)<needed:
        epoch+=1;order=list(train);random.Random(cfg['seed']+epoch).shuffle(order);stream.extend(order)
    n=cfg['effective_batch_size']
    return [stream[i:i+n] for i in range(0,needed,n)]
def learning_rate_factor(update,cfg):
    assert cfg['continuation_start']<=update<=cfg['max_updates']
    local=update-cfg['continuation_start']
    if local<=1:return cfg['initial_learning_rate']/cfg['learning_rate']
    if local<=cfg['warmup_updates']:
        return (cfg['initial_learning_rate']+(cfg['learning_rate']-cfg['initial_learning_rate'])*(local-1)/(cfg['warmup_updates']-1))/cfg['learning_rate']
    return 1.0
