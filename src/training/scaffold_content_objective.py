"""One shared forward; separately normalized scaffold and other-content CE."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

def scaffold_and_content_loss(hidden,projection,positions,content_length,gold_tokens,weight=.2,chunk_size=32):
    assert hidden.shape[0]==256 and 14<content_length<256
    assert len(positions)==len(set(positions))==15 and content_length in positions
    assert all(0<=p<=content_length for p in positions) and len(gold_tokens)>=content_length+1
    labels=torch.as_tensor(gold_tokens[:content_length+1],device=hidden.device,dtype=torch.long)
    anchors=torch.as_tensor(positions,device=hidden.device,dtype=torch.long)
    # Keep the scaffold projection's15-row shape identical to scaffold-only A.
    anchor_ce=F.cross_entropy(projection(hidden[anchors]).float(),labels[anchors],reduction='none')
    scaffold=anchor_ce.mean()
    anchor_set=set(positions);other=[p for p in range(content_length) if p not in anchor_set]
    assert len(other)==content_length-14 and other
    def projected_ce(h,y):return F.cross_entropy(projection(h).float(),y,reduction='sum')
    terms=[]
    for lo in range(0,len(other),chunk_size):
        index=torch.as_tensor(other[lo:lo+chunk_size],device=hidden.device,dtype=torch.long)
        h=hidden[index];y=labels[index]
        if torch.is_grad_enabled() and h.requires_grad:
            term=checkpoint(projected_ce,h,y,use_reentrant=False,preserve_rng_state=False)
        else:term=projected_ce(h,y)
        terms.append(term)
    auxiliary=torch.stack(terms).sum()/len(other)
    eos=anchors==content_length
    details=dict(content_sum=float(anchor_ce[~eos].detach().sum()),content_n=14,
        terminal_sum=float(anchor_ce[eos].detach().sum()),terminal_n=1,padding_sum=0.,padding_n=0,
        scaffold_loss=float(scaffold.detach()),auxiliary_content_loss=float(auxiliary.detach()),
        auxiliary_n=len(other),auxiliary_weight=weight)
    return scaffold+weight*auxiliary,details
