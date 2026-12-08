"""Pure position-selection control. Predicted token identities are never changed."""
def choose(state,tokens,confidence,quota,mask_id,deferred_ids):
    available=[i for i,t in enumerate(state) if t==mask_id]
    content=[i for i in available if tokens[i] not in deferred_ids and tokens[i]!=mask_id]
    padding=[i for i in available if tokens[i] in deferred_ids]
    masks=[i for i in available if tokens[i]==mask_id]
    order=lambda ids:sorted(ids,key=lambda i:(-confidence[i],i))
    picked=(order(content)+order(padding)+order(masks))[:quota]
    return picked,dict(quota=quota,available=len(available),content_candidates=len(content),padding_candidates=len(padding),mask_candidates=len(masks),content_committed=sum(i in content for i in picked),padding_committed=sum(i in padding for i in picked),mask_selected=sum(i in masks for i in picked))
