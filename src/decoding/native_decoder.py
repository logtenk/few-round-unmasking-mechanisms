"""Greedy native confidence decoding, with global or semi-autoregressive blocks.

Reference semantics: ML-GSAI/LLaDA generate.py, temperature=0, cfg_scale=0,
low_confidence, unmodified T=1 confidence, no EOS suppression. The full 256
canvas is present in every forward. Vocabulary projection is chunked to save RAM.
"""
import time
import torch
from common import CFG


def counts(length, rounds):
    q, r = divmod(length, rounds)
    return [q+(i < r) for i in range(rounds)]


@torch.no_grad()
def predictions(model, prompt, state):
    ids = torch.tensor([prompt+state]*CFG['inference_batch_size'], device='cuda')
    hidden = model.hidden(ids)[:, len(prompt):]
    tokens, confidence = [], []
    for lo in range(0, CFG['canvas'], 32):
        z = model.net.model.transformer.ff_out(hidden[:, lo:lo+32]).float()
        t = z[0].argmax(-1)
        tokens.extend(t.tolist())
        confidence.extend(z[0].softmax(-1).gather(-1, t[:, None]).squeeze(-1).tolist())
    return tokens, confidence


@torch.no_grad()
def generate(model, prompt, option):
    n, block = CFG['canvas'], option['block_length']
    assert n % block == 0 and option['rounds'] % (n//block) == 0
    state = [CFG['mask_token_id']]*n
    records = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for lo in range(0, n, block):
        for count in counts(block, option['rounds']//(n//block)):
            tick = time.perf_counter()
            tokens, confidence = predictions(model, prompt, state)
            candidates = [i for i in range(lo, lo+block) if state[i] == CFG['mask_token_id']]
            # Stable ties are recorded; all other choices follow native confidence.
            positions = sorted(candidates, key=lambda i:(-confidence[i], i))[:count]
            values = [tokens[i] for i in positions]
            for i, token in zip(positions, values):
                state[i] = token
            torch.cuda.synchronize()
            boundary = next((i for i,t in enumerate(state) if t in CFG['stop_token_ids']), n)
            records.append(dict(number=len(records)+1, positions=positions, tokens=values,
                 batch_size=len(positions), content_writes=sum(t not in CFG['stop_token_ids']+[CFG['mask_token_id']] for t in values),
                 revealed_after=sum(t != CFG['mask_token_id'] for t in state),
                 non_stop_revealed_after=sum(t not in CFG['stop_token_ids']+[CFG['mask_token_id']] for t in state),
                 provisional_boundary=boundary, seconds=time.perf_counter()-tick))
    boundary = next((i for i,t in enumerate(state) if t in CFG['stop_token_ids']), n)
    response = model.tokenizer.decode(state[:boundary], skip_special_tokens=True)
    for r in records:
        r['useful_content_writes'] = sum(p < boundary and t not in CFG['stop_token_ids']+[CFG['mask_token_id']] for p,t in zip(r['positions'],r['tokens']))
    torch.cuda.synchronize()
    return dict(response=response, state=state, response_tokens=boundary,
        total_rounds=len(records), total_seconds=time.perf_counter()-start, rounds=records,
        stop_token=state[boundary] if boundary<n else None, truncated=boundary==n,
        remaining_masks=state.count(CFG['mask_token_id']), adapter_active_all_rounds=True,
        native_option=option, timing='end-to-end; warmed model; load excluded; duplicated batch2')
