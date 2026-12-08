"""Uniform same-position answer CE, including one terminal EOS and no padding."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
def uniform_answer_loss(hidden,projection,content_length,gold_tokens,scale=1.2,chunk_size=32):
    assert hidden.shape[0]==256 and 0<content_length<256 and len(gold_tokens)>=content_length+1
    labels=torch.as_tensor(gold_tokens[:content_length+1],device=hidden.device,dtype=torch.long)
    def term(h,y):return F.cross_entropy(projection(h).float(),y,reduction='sum')
    sums=[]
    for lo in range(0,len(labels),chunk_size):
        h=hidden[lo:lo+chunk_size][:len(labels)-lo];y=labels[lo:lo+chunk_size]
        sums.append(checkpoint(term,h,y,use_reentrant=False,preserve_rng_state=False) if torch.is_grad_enabled() and h.requires_grad else term(h,y))
    mean=torch.stack(sums).sum()/len(labels)
    return scale*mean,dict(answer_loss=float(mean.detach()),supervised_tokens=len(labels),content_n=content_length,terminal_n=1,padding_n=0,loss_scale=scale)
