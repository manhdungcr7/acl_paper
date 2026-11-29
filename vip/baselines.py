"""Compute-matched baselines (E3). Each baseline repeats its own unit of work, validating
every new unique candidate with the same validator, until it has used the same number of
token evaluations as VIP on that question."""
import time

import torch

from .common import TokenCounter, chat_prefix, LIST_INSTRUCTION, list_prefix, model_device, norm, parse_list
from .scoring import validator_scores


@torch.no_grad()
def _generate(model, tok, prompt, counter, n=1, temperature=1.0, top_p=1.0, max_new=400, greedy=False):
    dev = model_device(model)
    enc = tok(prompt, add_special_tokens=False, return_tensors="pt").to(dev)
    kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id, num_return_sequences=n)
    if greedy:
        kw.update(do_sample=False)
    else:
        kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=0)
    out = model.generate(**enc, **kw)
    P = enc["input_ids"].shape[1]
    texts = []
    stop = {tok.pad_token_id} | set(tok.eos_token_id if isinstance(tok.eos_token_id, list)
                                     else [tok.eos_token_id])
    for row in out:
        gen = row[P:].tolist()
        for j, t in enumerate(gen):          # count only tokens up to the first stop token
            if t in stop:
                gen = gen[:j + 1]
                break
        counter.add(P + len(gen))
        texts.append(tok.decode(gen, skip_special_tokens=True))
    return texts


def _unit_sampling(model, tok, item, state, counter, temperature):
    texts = _generate(model, tok, list_prefix(tok, item["question"], "chat"), counter,
                      n=4, temperature=temperature)
    return [a for t in texts for a in parse_list("-" + t)]


def _unit_verbalized(model, tok, item, state, counter):
    msg = (f"{item['question']}\nGenerate 5 different correct answers. Put each on its own line "
           "starting with '- ', followed by its probability in parentheses, for example "
           "'- Answer (probability: 0.12)'.")
    texts = _generate(model, tok, chat_prefix(tok, msg), counter, n=2, temperature=1.0)
    return [a for t in texts for a in parse_list(t)]


def _unit_exclusion(model, tok, item, state, counter):
    seen = state.setdefault("names", [])
    if not seen:
        msg = f"{item['question']}\n{LIST_INSTRUCTION}"
    else:
        msg = (f"{item['question']}\nYou have already listed: {'; '.join(seen)}.\n"
               "List 5 more correct answers that are NOT already listed, one per line, "
               "each line starting with '- '. Give only the names.")
    texts = _generate(model, tok, chat_prefix(tok, msg), counter, n=1, temperature=1.0)
    new = [a for t in texts for a in parse_list(t)]
    for a in new:
        if norm(a) not in {norm(s) for s in seen}:
            seen.append(a)
    return new


def _unit_tail_prompt(model, tok, item, state, counter):
    """Ask explicitly for lesser-known correct answers, excluding those already given."""
    seen = state.setdefault("names", [])
    msg = (f"{item['question']}\nList correct answers that are less well known, avoiding the most "
           "famous ones" + (f" and the ones already listed: {'; '.join(seen)}" if seen else "") +
           ". One per line, each line starting with '- '. Give only the names.")
    texts = _generate(model, tok, chat_prefix(tok, msg), counter, n=1, temperature=1.0)
    new = [a for t in texts for a in parse_list(t)]
    for a in new:
        if norm(a) not in {norm(s) for s in seen}:
            seen.append(a)
    return new


def _unit_thinking(model, tok, item, state, counter):
    prompt = chat_prefix(tok, f"{item['question']}\n{LIST_INSTRUCTION}", thinking=True)
    texts = _generate(model, tok, prompt, counter, n=1, temperature=0.6, top_p=0.95, max_new=2048)
    out = []
    for t in texts:
        ans = t.split("</think>")[-1] if "</think>" in t else ""
        out += parse_list(ans)
    return out


LETTERS = "ABCDEFGHIJKLMNOPRSTW"   # initials ordered so the most common ones come early


def _unit_alphabet(model, tok, item, state, counter):
    """Structured decomposition: one call per initial letter, cycling through LETTERS, asking
    for correct answers whose name starts with that letter (logit-free, splits the search space)."""
    i = state.get("i", 0)
    state["i"] = i + 1
    letter = LETTERS[i % len(LETTERS)]
    msg = (f"{item['question']}\n"
           f"List correct answers whose name starts with the letter {letter}. "
           "One per line, each line starting with '- '. Give only the names.")
    texts = _generate(model, tok, chat_prefix(tok, msg), counter, n=1, temperature=1.0)
    return [a for t in texts for a in parse_list(t)]


UNITS = {
    "alphabet": _unit_alphabet,
    "sample_t1": lambda m, t, i, s, c: _unit_sampling(m, t, i, s, c, 1.0),
    "sample_t15": lambda m, t, i, s, c: _unit_sampling(m, t, i, s, c, 1.5),
    "verbalized": _unit_verbalized,
    "exclusion": _unit_exclusion,
    "tail_prompt": _unit_tail_prompt,
    "thinking": _unit_thinking,
}


def run_baseline(model, tok, item, name, budget, max_units=200):
    """Repeat the baseline's unit until `budget` token evaluations are used (incl. validation)."""
    t0 = time.time()
    counter = TokenCounter()
    state, pool, seen = {}, [], set()
    units = 0
    while counter.n < budget and units < max_units:
        new = UNITS[name](model, tok, item, state, counter)
        units += 1
        fresh = []
        for a in new:
            k = norm(a)
            if k and k not in seen:
                seen.add(k)
                fresh.append(a)
        if fresh:
            V = validator_scores(model, tok, item["question"], fresh, "chat", counter)
            pool += [{"answer": a, "V": float(v), "unit": units} for a, v in zip(fresh, V)]
    return {"qid": item["qid"], "method": name, "candidates": pool, "units": units,
            "token_evals": counter.n, "budget": budget, "seconds": time.time() - t0}
