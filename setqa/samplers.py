"""Token-level and sequence-level sampling processors (version-independent PyTorch).

Covers:
  - Temperature, Top-k (Fan et al., ACL 2018), Top-p / Nucleus (Holtzman et al., ICLR 2020)
  - Locally Typical Sampling (Meister et al., TACL 2023)
  - Eta Sampling (Hewitt et al., Findings EMNLP 2022)
  - Min-p Sampling (Nguyen et al., ICLR 2025 Oral)
  - Top-n-sigma Logit Sampling (Tang et al., ACL 2025)
  - EDT: Entropy-based Dynamic Temperature (Zhang et al., 2024)
  - Prefix-Trie Sampling Without Replacement (Kool et al., ICML 2019)
  - DoLa: Decoding by Contrasting Layers (Chuang et al., ICLR 2024)
"""
import math

import torch
import torch.nn.functional as F
from transformers import LogitsProcessor, LogitsProcessorList


def _safe_mask(scores, bad_mask):
    """Mask out `bad_mask` while keeping at least the argmax token finite per row."""
    top1 = scores.argmax(dim=-1, keepdim=True)
    bad_mask = bad_mask.clone()
    bad_mask.scatter_(1, top1, False)
    return scores.masked_fill(bad_mask, float("-inf"))


class TemperatureProcessor(LogitsProcessor):
    def __init__(self, temperature: float):
        self.t = float(temperature)

    def __call__(self, input_ids, scores):
        if self.t == 1.0:
            return scores
        return scores / self.t


class TopKProcessor(LogitsProcessor):
    """Fan et al. (ACL 2018): keep the k highest-logit tokens."""

    def __init__(self, k: int):
        self.k = int(k)

    def __call__(self, input_ids, scores):
        if self.k <= 0 or self.k >= scores.shape[-1]:
            return scores
        thr = torch.topk(scores, self.k, dim=-1).values[:, -1:]
        return _safe_mask(scores, scores < thr)


class TopPProcessor(LogitsProcessor):
    """Holtzman et al. (ICLR 2020): keep smallest set of top tokens with cumulative prob >= p."""

    def __init__(self, p: float):
        self.p = float(p)

    def __call__(self, input_ids, scores):
        if self.p >= 1.0:
            return scores
        sorted_logits, sorted_idx = torch.sort(scores.float(), descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = probs.cumsum(dim=-1)
        remove_sorted = (cum_probs - probs) >= self.p
        remove_sorted[:, 0] = False
        bad = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, sorted_idx, remove_sorted)
        return _safe_mask(scores, bad)


class MinPProcessor(LogitsProcessor):
    """Nguyen et al. (ICLR 2025 Oral): keep tokens with p(v) >= min_p * max_w p(w)."""

    def __init__(self, min_p: float):
        self.log_min_p = math.log(float(min_p))

    def __call__(self, input_ids, scores):
        s = scores.float()
        thr = s.max(dim=-1, keepdim=True).values + self.log_min_p
        return _safe_mask(scores, s < thr)


class TopNSigmaProcessor(LogitsProcessor):
    """Tang et al. (ACL 2025): pre-softmax logit threshold z_v >= max(z) - n * std(z)."""

    def __init__(self, n: float = 1.0):
        self.n = float(n)

    def __call__(self, input_ids, scores):
        s = scores.float()
        valid = torch.isfinite(s)
        cnt = valid.sum(dim=-1, keepdim=True).clamp(min=1)
        s0 = torch.where(valid, s, torch.zeros_like(s))
        mean = s0.sum(dim=-1, keepdim=True) / cnt
        var = torch.where(valid, (s - mean) ** 2, torch.zeros_like(s)).sum(dim=-1, keepdim=True) / cnt
        mx = s.masked_fill(~valid, float("-inf")).max(dim=-1, keepdim=True).values
        thr = mx - self.n * var.sqrt()
        return _safe_mask(scores, s < thr)


class LocallyTypicalProcessor(LogitsProcessor):
    """Meister et al. (TACL 2023): keep tokens closest in surprisal -log p(v) to entropy H(p)."""

    def __init__(self, mass: float = 0.9):
        self.mass = float(mass)

    def __call__(self, input_ids, scores):
        lp = F.log_softmax(scores.float(), dim=-1)
        p = lp.exp()
        ent = -(p * lp.masked_fill(~torch.isfinite(lp), 0.0)).sum(dim=-1, keepdim=True)
        dev = ((-lp) - ent).abs()
        _, sorted_idx = torch.sort(dev, dim=-1, descending=False)
        sorted_p = p.gather(-1, sorted_idx)
        cum_p = sorted_p.cumsum(dim=-1)
        remove_sorted = (cum_p - sorted_p) >= self.mass
        remove_sorted[:, 0] = False
        bad = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, sorted_idx, remove_sorted)
        return _safe_mask(scores, bad)


class EtaProcessor(LogitsProcessor):
    """Hewitt et al. (Findings EMNLP 2022): keep tokens with p(v) >= min(eps, sqrt(eps)*exp(-H))."""

    def __init__(self, eps: float = 3e-4):
        self.eps = float(eps)
        self.sqrt_eps = math.sqrt(self.eps)

    def __call__(self, input_ids, scores):
        lp = F.log_softmax(scores.float(), dim=-1)
        p = lp.exp()
        ent = -(p * lp.masked_fill(~torch.isfinite(lp), 0.0)).sum(dim=-1, keepdim=True)
        eta = torch.clamp(self.sqrt_eps * torch.exp(-ent), max=self.eps)
        return _safe_mask(scores, p < eta)


class EDTProcessor(LogitsProcessor):
    """Zhang et al. (2024): Entropy-based Dynamic Temperature T(H) = T_0 * N^(theta / H)."""

    def __init__(self, t0: float = 1.5, theta: float = 1.0, base: float = 0.8, min_t: float = 0.05):
        self.t0 = float(t0)
        self.theta = float(theta)
        self.base = float(base)
        self.min_t = float(min_t)

    def __call__(self, input_ids, scores):
        lp = F.log_softmax(scores.float(), dim=-1)
        p = lp.exp()
        raw_ent = -(p * lp.masked_fill(~torch.isfinite(lp), 0.0)).sum(dim=-1, keepdim=True)
        ent = raw_ent.clamp(min=1e-4)
        dyn_t = (self.t0 * (self.base ** (self.theta / ent))).clamp(min=self.min_t, max=self.t0)
        return (scores.float() / dyn_t).to(scores.dtype)


class PrefixTrieWORProcessor(LogitsProcessor):
    """Sequence-level Sampling Without Replacement over sampled answers (Kool et al., ICML 2019).
    Given a per-row trie mapping entity token prefix `(t_1, ..., t_{m-1})` -> `{t_m}`, masks out
    the completing token `t_m` so already-sampled entity token sequences cannot be drawn again."""

    def __init__(self, tok, init_len: int, tries_per_row: list, nl_ids: set, bullet_chars=" \t-*•–\"'"):
        self.tok = tok
        self.init_len = init_len
        self.tries = tries_per_row
        self.nl_ids = nl_ids
        self.bullet_chars = set(bullet_chars)

    def _strip_bullet(self, line):
        k = 0
        while k < len(line):
            piece = self.tok.decode([line[k]])
            if piece and all(c in self.bullet_chars for c in piece):
                k += 1
            else:
                break
        return tuple(line[k:])

    def _split_lines_and_current(self, gen_ids):
        done_seqs = []
        start = 0
        for idx, tid in enumerate(gen_ids):
            if tid in self.nl_ids:
                seq = self._strip_bullet(gen_ids[start:idx])
                if seq:
                    done_seqs.append(seq)
                start = idx + 1
        return done_seqs, self._strip_bullet(gen_ids[start:])

    def __call__(self, input_ids, scores):
        out = scores
        for b, trie in enumerate(self.tries):
            gen_ids = input_ids[b, self.init_len:].tolist()
            done_seqs, cur_prefix = self._split_lines_and_current(gen_ids)
            local_blocked = set(trie.get(cur_prefix, ())) if trie else set()
            for seq in done_seqs:
                if seq[:-1] == cur_prefix:
                    local_blocked.add(seq[-1])
            if local_blocked:
                if out is scores:
                    out = scores.clone()
                bad = torch.zeros(out.shape[-1], dtype=torch.bool, device=out.device)
                valid_ids = [t for t in local_blocked if 0 <= t < out.shape[-1]]
                if valid_ids:
                    bad[valid_ids] = True
                    if (~bad & torch.isfinite(out[b])).any():
                        out[b, bad] = float("-inf")
        return out


def build_wor_trie(tok, seen_answers: list) -> dict:
    """Map `(t_1, ..., t_{m-1})` -> set of forbidden final tokens `t_m` for seen answers."""
    trie = {}
    for a in seen_answers:
        for surface in (f" {a}", a):
            ids = tok(surface, add_special_tokens=False)["input_ids"]
            if ids:
                trie.setdefault(tuple(ids[:-1]), set()).add(ids[-1])
    return trie


class DoLaProcessor(LogitsProcessor):
    """Chuang et al. (ICLR 2024, Eq. 2-5): dynamically select per-row premature layer j* from
    candidate upper-bucket layers maximizing Jensen-Shannon divergence JSD(p_N || p_j), then
    contrast log p_N - log p_{j*} subject to the Adaptive Plausibility Constraint alpha."""

    def __init__(self, state: dict, norm_mod, lm_head, alpha: float = 0.1):
        self.state = state
        self.norm = norm_mod
        self.lm_head = lm_head
        self.log_alpha = math.log(float(alpha))

    def __call__(self, input_ids, scores):
        hs_list = self.state.get("hs")
        if not hs_list:
            return scores
        lp_final = F.log_softmax(scores.float(), dim=-1)
        p_final = lp_final.exp()
        lp_f_safe = lp_final.masked_fill(~torch.isfinite(lp_final), 0.0)

        best_jsd = None
        best_lp_pre = None
        for h_j in hs_list:
            lp_j = F.log_softmax(self.lm_head(self.norm(h_j)).float(), dim=-1)
            p_j = lp_j.exp()
            lm = (0.5 * (p_final + p_j).clamp_(min=1e-12)).log_()
            kl_f = (p_final * (lp_f_safe - lm)).sum(dim=-1)
            lp_j_safe = lp_j.masked_fill(~torch.isfinite(lp_j), 0.0)
            kl_j = (p_j * (lp_j_safe - lm)).sum(dim=-1)
            jsd = 0.5 * (kl_f + kl_j)
            del p_j, lm, kl_f, lp_j_safe, kl_j
            if best_jsd is None:
                best_jsd, best_lp_pre = jsd, lp_j
            else:
                pick = (jsd > best_jsd).unsqueeze(-1)
                best_jsd = torch.maximum(best_jsd, jsd)
                best_lp_pre = torch.where(pick, lp_j, best_lp_pre)
                del lp_j

        thr = lp_final.max(dim=-1, keepdim=True).values + self.log_alpha
        contrasted = lp_final - best_lp_pre
        del p_final, lp_f_safe, best_jsd, best_lp_pre
        return _safe_mask(contrasted, lp_final < thr).to(scores.dtype)


def build_processor_list(spec: dict, dola_bundle=None, wor_bundle=None) -> LogitsProcessorList:
    """Construct the exact ordered LogitsProcessorList for a sampler specification."""
    procs = LogitsProcessorList()
    kind = spec.get("kind", "temp")
    temp = float(spec.get("temperature", 1.0))

    if wor_bundle is not None:
        procs.append(wor_bundle)

    if kind == "dola" and dola_bundle is not None:
        procs.append(dola_bundle)
        procs.append(TemperatureProcessor(temp))
    elif kind == "top_nsigma":
        # Pre-softmax logit std filter (temperature-invariant), followed by temperature scaling
        procs.append(TopNSigmaProcessor(spec.get("nsigma", 1.0)))
        procs.append(TemperatureProcessor(temp))
    elif kind == "edt":
        # Zhang et al. (2024, Sec. 3.3 & 4.1): dynamic entropy temperature followed by Top-p=0.95
        procs.append(EDTProcessor(t0=spec.get("t0", 1.0), theta=spec.get("theta", 1.0),
                                  base=spec.get("base", 0.8)))
        if spec.get("top_p", 0.95) < 1.0:
            procs.append(TopPProcessor(spec.get("top_p", 0.95)))
    else:
        procs.append(TemperatureProcessor(temp))
        if kind == "top_k":
            procs.append(TopKProcessor(spec["top_k"]))
        elif kind == "top_p":
            procs.append(TopPProcessor(spec["top_p"]))
        elif kind == "min_p":
            procs.append(MinPProcessor(spec["min_p"]))
        elif kind == "typical":
            procs.append(LocallyTypicalProcessor(spec.get("typical_p", 0.9)))
        elif kind == "eta":
            procs.append(EtaProcessor(spec.get("eta_eps", 3e-4)))
        elif kind == "thinking":
            if spec.get("top_k"):
                procs.append(TopKProcessor(spec["top_k"]))
            if spec.get("top_p", 1.0) < 1.0:
                procs.append(TopPProcessor(spec["top_p"]))
    return procs
