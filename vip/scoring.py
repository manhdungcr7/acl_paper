"""Prefix-cached scoring of known answers (E1, E2).

For one shared prefix and many continuations, the prefix is run once and its
key/value cache is replicated across a batch of continuations.
"""
import copy

import torch
import torch.nn.functional as F

from .common import (TokenCounter, add_special, list_prefix, model_device,
                     validator_parts, yes_no_ids)


def _prefix_cache(model, ids, counter):
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    counter.add(ids.shape[1])
    return out.past_key_values, out.logits[:, -1, :].float()


@torch.no_grad()
def score_continuations(model, tok, prefix_text, conts, mode, counter=None,
                        batch_size=32, want_next=None, special=None):
    """Score continuations after a shared prefix.

    Returns one dict per continuation with
      logp      : sum of log-probabilities of the continuation tokens
      ntok      : number of continuation tokens
      min_rel   : min over tokens of [log p(token) - log max p] (plausibility margin)
      next      : if want_next=(a_id, b_id): p(a)/(p(a)+p(b)) after the continuation
    """
    counter = counter or TokenCounter()
    dev = model_device(model)
    special = add_special(tok, mode) if special is None else special
    pre_ids = tok(prefix_text, add_special_tokens=special, return_tensors="pt")["input_ids"].to(dev)
    cont_ids = [tok(c, add_special_tokens=False)["input_ids"] for c in conts]
    results = [None] * len(conts)
    order = sorted(range(len(conts)), key=lambda i: len(cont_ids[i]))
    base_cache, last_logits = _prefix_cache(model, pre_ids, counter)
    P = pre_ids.shape[1]
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        B = len(idx)
        L = max(len(cont_ids[i]) for i in idx)
        inp = torch.full((B, L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((B, P + L), dtype=torch.long)
        mask[:, :P] = 1
        for r, i in enumerate(idx):
            c = cont_ids[i]
            inp[r, :len(c)] = torch.tensor(c)
            mask[r, P:P + len(c)] = 1
        cache = copy.deepcopy(base_cache)
        cache.batch_repeat_interleave(B)
        out = model(input_ids=inp.to(dev), attention_mask=mask.to(dev),
                    past_key_values=cache, use_cache=True)
        counter.add(sum(len(cont_ids[i]) for i in idx))
        logits = out.logits.float()
        # logits predicting token j of the continuation: j==0 -> prefix last logits, else logits[j-1]
        lp_all = torch.cat([last_logits.expand(B, -1).unsqueeze(1), logits[:, :-1, :]], dim=1)
        lp_all = F.log_softmax(lp_all, dim=-1)
        for r, i in enumerate(idx):
            c = cont_ids[i]
            n = len(c)
            if n == 0:
                results[i] = {"logp": 0.0, "ntok": 0, "min_rel": 0.0}
                continue
            tgt = torch.tensor(c, device=lp_all.device)
            tok_lp = lp_all[r, torch.arange(n), tgt]
            mx = lp_all[r, :n, :].max(dim=-1).values
            rel = tok_lp - mx
            res = {"logp": float(tok_lp.sum()), "ntok": n, "min_rel": float(rel.min()),
                   "rel_first": float(rel[0]),
                   "min_rel_rest": float(rel[1:].min()) if n > 1 else 0.0}
            if want_next is not None:
                nl = F.log_softmax(logits[r, n - 1], dim=-1)
                a, b = nl[want_next[0]].exp(), nl[want_next[1]].exp()
                res["next"] = float(a / (a + b))
            results[i] = res
    return results


def answer_logp(model, tok, question, answers, mode, counter=None, batch_size=32):
    """log p(' answer\\n' | list prefix for `question`) for each answer."""
    pre = list_prefix(tok, question, mode)
    return score_continuations(model, tok, pre, [f" {a}\n" for a in answers], mode,
                               counter=counter, batch_size=batch_size)


def validator_scores(model, tok, question, answers, mode, counter=None, batch_size=32):
    """V(answer | question) = p(Yes) / (p(Yes) + p(No)), each answer in its own prompt."""
    pre, post = validator_parts(tok, question, mode)
    yn = yes_no_ids(tok, mode)
    res = score_continuations(model, tok, pre, [f" {a}{post}" for a in answers], mode,
                              counter=counter, batch_size=batch_size, want_next=yn)
    return [r["next"] for r in res]
