"""VIP: Validator-In-the-loop, Prior-corrected enumeration (Algorithm 1 of the paper)."""
import copy
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .common import TokenCounter, list_prefix, model_device, norm
from .scoring import score_continuations, validator_scores


# ---------------------------------------------------------------------------
# vocabulary masks
# ---------------------------------------------------------------------------
class VocabInfo:
    """Which tokens end an item (start with a newline / EOS) and which are disallowed inside one."""

    def __init__(self, tok, vocab_size, device):
        delim = torch.zeros(vocab_size, dtype=torch.bool)
        bad = torch.zeros(vocab_size, dtype=torch.bool)
        for i in range(min(vocab_size, len(tok))):
            s = tok.decode([i])
            if "\n" in s:
                if s.startswith("\n"):
                    delim[i] = True
                else:
                    bad[i] = True          # text merged with a newline: never used inside items
        eos = tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id]
        for e in eos:
            if e is not None and e < vocab_size:
                delim[e] = True
        specials = set(getattr(tok, "all_special_ids", [])) | set(getattr(tok, "added_tokens_encoder", {}).values())
        for t in specials:
            if t < vocab_size and t not in eos:
                bad[t] = True              # e.g. <think>, </think>, <|im_start|>
        self.delim = delim.to(device)
        self.bad = bad.to(device)


def clean_name(text):
    """Keep the name only: cut a parenthetical or a dash-separated gloss (" - born in ...")."""
    for sep in (" (", "(", " - ", " – ", " — ", " -- "):
        text = text.split(sep)[0]
    return text.strip(" -–—,;:")


def _forward(model, ids, cache, counter):
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    counter.add(ids.numel())
    return out.past_key_values, F.log_softmax(out.logits[:, -1, :].float(), dim=-1)


def _prefix(model, tok, text, counter):
    dev = model_device(model)
    ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    with torch.no_grad():
        return _forward(model, ids, None, counter)


def _mask_row(lp, text, blocked, vi):
    """Disallow merged-newline tokens; allow the delimiter only if the item is non-empty and
    does not complete an already proposed answer."""
    lp = lp.masked_fill(vi.bad, float("-inf"))
    t = text.strip()
    if not t or norm(t) in blocked:
        lp = lp.masked_fill(vi.delim, float("-inf"))
    return lp


@torch.no_grad()
def greedy_item(model, tok, cache, logp, blocked, vi, counter, max_len=12):
    """The model's own next answer c0 (greedy). If the model would end the item on an answer
    that was already proposed, there is no new c0 this round (returns ""): greedy decoding cannot
    backtrack, and forcing it past the blocked delimiter would only append a suffix to a repeat."""
    toks = []
    for _ in range(max_len):
        text = tok.decode(toks)
        raw = logp[0].masked_fill(vi.bad, float("-inf"))
        if bool(vi.delim[int(raw.argmax())]) and text.strip() and norm(text.strip()) in blocked:
            return ""
        row = _mask_row(logp[0], text, blocked, vi)
        t = int(row.argmax())
        if bool(vi.delim[t]):
            return text.strip()
        toks.append(t)
        cache, logp = _forward(model, torch.tensor([[t]], device=logp.device), cache, counter)
    return tok.decode(toks).strip()


@torch.no_grad()
def corrected_beam(model, tok, cache_x, lp_x, cache_r, lp_r, lam, beta, width, max_len,
                   blocked, vi, counter, length_norm=False, beta_cont=0.1):
    """Beam search over complete answers scored by sum_t [log p(t|x) - lam * log p(t|xbar)].

    Plausibility: a token is expanded only if log p(t|x) >= log(b) + max_t' log p(t'|x), with
    b = beta for the first token of the answer (loose, so rare answers survive) and
    b = beta_cont for later tokens (the contrastive-decoding default 0.1), so that the search
    only follows continuations the model itself finds plausible.
    Returns a list of (answer_text, corrected_score) for finished beams, best first.
    """
    log_b1, log_bc = torch.log(torch.tensor(beta)), torch.log(torch.tensor(beta_cont))
    use_ref = lam != 0.0 and cache_r is not None
    active = [([], 0.0)]            # (tokens, summed score) aligned with cache rows
    finished = []
    for step in range(max_len + 1):
        if not active:
            break
        n = len(active)
        g = lp_x - lam * lp_r if use_ref else lp_x.clone()
        log_beta = (log_b1 if step == 0 else log_bc).to(lp_x.device)
        plaus = lp_x >= (lp_x.max(dim=-1, keepdim=True).values + log_beta)
        g = g.masked_fill(~plaus, float("-inf"))
        cands = []
        for r, (toks, sc) in enumerate(active):
            row = _mask_row(g[r], tok.decode(toks), blocked, vi)
            if step == max_len:                       # length cap: only the delimiter may follow
                row = row.masked_fill(~vi.delim, float("-inf"))
            k = min(width, int(torch.isfinite(row).sum()))
            if k == 0:
                continue
            vals, ids = row.topk(k)
            for v, t in zip(vals.tolist(), ids.tolist()):
                tot = sc + v
                key = tot / (len(toks) + 1) if length_norm else tot
                cands.append((key, r, t, tot))
        cands.sort(key=lambda c: -c[0])
        new_active, parents, next_tok = [], [], []
        for key, r, t, tot in cands:
            toks = active[r][0]
            if bool(vi.delim[t]):
                finished.append((tok.decode(toks).strip(), key))
            elif len(new_active) < width:
                new_active.append((toks + [t], tot))
                parents.append(r)
                next_tok.append(t)
            if len(new_active) >= width and len(finished) >= 4 * width:
                break
        active = new_active
        if not active:
            break
        idx = torch.tensor(parents, device=lp_x.device)
        cache_x.reorder_cache(idx)
        ids = torch.tensor(next_tok, device=lp_x.device).unsqueeze(1)
        cache_x, lp_x = _forward(model, ids, cache_x, counter)
        if use_ref:
            cache_r.reorder_cache(idx)
            cache_r, lp_r = _forward(model, ids, cache_r, counter)
    finished.sort(key=lambda f: -f[1])
    return finished


@dataclass
class VIPConfig:
    lam: float = 1.0
    beta: float = 1e-4              # plausibility for the first token of an answer
    beta_cont: float = 0.1          # plausibility for later tokens
    width: int = 16
    m: int = 4
    tau_loop: float = 0.5
    patience: int = 2
    rounds: int = 30
    max_len: int = 12
    length_norm: bool = False
    reference: str = "q_bar"        # q_bar | q_super | q_inv | empty
    share_list: bool = False        # ablation: reference also sees the accepted list
    use_validator: bool = True      # ablation: no validator
    use_c0: bool = True             # ablation: no uncorrected greedy candidate


@dataclass
class VIPResult:
    qid: str
    candidates: list = field(default_factory=list)   # dicts: answer, V, S, round, source, accepted
    accepted: list = field(default_factory=list)
    rounds: int = 0
    token_evals: int = 0
    seconds: float = 0.0


def _reference_question(item, cfg):
    return {"q_bar": item["q_bar"], "q_super": item["q_super"],
            "q_inv": item["q_inv"], "empty": ""}[cfg.reference]


@torch.no_grad()
def run_vip(model, tok, item, cfg, vi=None):
    """Run VIP on one question. `item` follows data/*.jsonl."""
    t0 = time.time()
    counter = TokenCounter()
    dev = model_device(model)
    vi = vi or VocabInfo(tok, model.get_output_embeddings().weight.shape[0], dev)
    q = item["question"]
    qref = _reference_question(item, cfg)
    use_ref = cfg.lam != 0.0
    E, S, cands = [], set(), []
    res = VIPResult(qid=item["qid"])
    ref_cache0 = ref_lp0 = None
    if use_ref and not cfg.share_list:
        ref_cache0, ref_lp0 = _prefix(model, tok, list_prefix(tok, qref, "chat"), counter)
    miss, b = 0, 0
    while miss < cfg.patience and b < cfg.rounds:
        x_text = list_prefix(tok, q, "chat", E)
        cache_x, lp_x = _prefix(model, tok, x_text, counter)
        c0 = (greedy_item(model, tok, copy.deepcopy(cache_x), lp_x, S, vi, counter, cfg.max_len)
              if cfg.use_c0 else "")
        if use_ref:
            if cfg.share_list:
                cache_r, lp_r = _prefix(model, tok, list_prefix(tok, qref, "chat", E), counter)
            else:
                cache_r, lp_r = copy.deepcopy(ref_cache0), ref_lp0.clone()
        else:
            cache_r = lp_r = None
        beams = corrected_beam(model, tok, cache_x, lp_x, cache_r, lp_r, cfg.lam, cfg.beta,
                               cfg.width, cfg.max_len, S, vi, counter, cfg.length_norm, cfg.beta_cont)
        K, seen = [], set()
        for text, sc in ([(c0, None)] if c0 else []) + beams:
            text = clean_name(text)
            k = norm(text)
            if not k or k in S or k in seen:
                continue
            seen.add(k)
            K.append({"answer": text, "beam_score": sc, "source": "c0" if sc is None and text == c0 else "beam"})
            if len(K) >= cfg.m + 1:
                break
        if not K:
            miss += 1
            b += 1
            continue
        if cfg.use_validator:
            V = validator_scores(model, tok, q, [k["answer"] for k in K], "chat", counter)
        else:
            # rank by corrected score of the whole answer (scored in both streams)
            px = score_continuations(model, tok, x_text, [f" {k['answer']}\n" for k in K], "chat", counter)
            if use_ref:
                rtext = list_prefix(tok, qref, "chat", E if cfg.share_list else ())
                pr = score_continuations(model, tok, rtext, [f" {k['answer']}\n" for k in K], "chat", counter)
                V = [a["logp"] - cfg.lam * r["logp"] for a, r in zip(px, pr)]
            else:
                V = [a["logp"] for a in px]
        A = []
        for k, v in zip(K, V):
            k.update({"V": float(v), "round": b})
            S.add(norm(k["answer"]))
            acc = (v >= cfg.tau_loop) if cfg.use_validator else True
            k["accepted"] = bool(acc)
            if acc:
                A.append(k["answer"])
            cands.append(k)
        if A:
            vs = {k["answer"]: k["V"] for k in K}
            E += sorted(A, key=lambda a: -vs[a])          # higher-scored answers first
            miss = 0
        else:
            miss += 1
        b += 1
    res.candidates, res.accepted, res.rounds = cands, E, b
    res.token_evals, res.seconds = counter.n, time.time() - t0
    return res
