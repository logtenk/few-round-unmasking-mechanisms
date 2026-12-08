"""Deterministic full batches; every example appears once in each shuffled pass."""
import math,random
def batches(train,cfg):
    stream=[];epoch=0;needed=cfg['max_updates']*cfg['effective_batch_size']
    while len(stream)<needed:
        epoch+=1;order=list(train);random.Random(cfg['seed']+epoch).shuffle(order);stream.extend(order)
    n=cfg['effective_batch_size']
    return [stream[i:i+n] for i in range(0,needed,n)]
def learning_rate_factor(update,cfg):
    warm=cfg['warmup_updates'];total=cfg['max_updates']
    peak=cfg['learning_rate'];lo=cfg['initial_learning_rate'];end=cfg['final_learning_rate']
    if update<=warm:return (lo+(peak-lo)*(update-1)/(warm-1))/peak
    return (end+(peak-end)*.5*(1+math.cos(math.pi*(update-warm)/(total-warm))))/peak
