"""Model wrapper: chat prompts, batched generation, custom samplers, and token accounting.

Cost rule (the inference budget): every call costs the tokens the model reads (prompt) plus
the tokens it writes (up to and including the end-of-turn token, or up to the call's own
`max_new`). Calls are independent, so a prompt read in two calls is paid twice. The only
exception is a call that continues the same sequence (`paid_prefix`): the part already paid
for is not paid again, as it would be served from the cache.
"""
from dataclasses import dataclass, field
from typing import Optional

import torch

from .samplers import (DoLaProcessor, PrefixTrieWORProcessor,
                       build_processor_list, build_wor_trie)

MODELS = {
    "qwen3-4b": "Qwen/Qwen3-4B",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",            # local smoke tests only
    "olmo2-7b": "allenai/OLMo-2-1124-7B-Instruct",
}


@dataclass
class Request:
    prompt: str
    max_new: int
    sampler: dict = field(default_factory=lambda: {"kind": "greedy"})
    wor_seen: Optional[tuple] = None  # tuple of already-sampled entity names (for without-replacement)
    paid_prefix: int = 0              # prompt tokens already paid by an earlier call (continuation)

    def batch_key(self):
        return tuple(sorted(self.sampler.items())) + (("wor", self.wor_seen is not None),)


@dataclass
class Response:
    text: str
    n_prompt: int
    n_gen: int
    finished: bool                    # ended with end-of-turn (False = cut at max_new)
    cost: int = field(init=False)

    def __post_init__(self):
        self.cost = self.n_prompt + self.n_gen


class LLM:
    def __init__(self, key, device="cuda:0", dtype=torch.float16, max_batch_tokens=24000):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name = MODELS.get(key, key)
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        import transformers
        kw = {"dtype": dtype} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": dtype}
        if device == "auto":      # 7-8B models: shard the layers over all visible GPUs
            self.model = AutoModelForCausalLM.from_pretrained(name, device_map="auto", **kw).eval()
            self.device = self.model.device
        else:
            self.model = AutoModelForCausalLM.from_pretrained(name, **kw).to(device).eval()
            self.device = device
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos]) | {self.tok.eos_token_id}
        self.max_batch_tokens = max_batch_tokens
        self.key = key
        self._tok_len_cache = {}
        if device == "auto" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            free_gb = max(0.5, min(
                (torch.cuda.get_device_properties(i).total_memory - torch.cuda.memory_allocated(i)) / (1024 ** 3)
                for i in range(torch.cuda.device_count())))
        elif str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
            total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
            used_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
            free_gb = max(0.5, total_gb - used_gb)
        else:
            free_gb = 8.0
        # Scale batch cap safely by headroom VRAM above model weights (handles 4GB laptop & 16GB T4 on 4B/8B)
        self.max_bs = 8 if free_gb < 2.8 else (64 if free_gb >= 6.0 else 24)
        self.max_bs_dola = max(4, self.max_bs // 2)
        if free_gb < 2.8:
            self.max_batch_tokens = min(self.max_batch_tokens, 3000)
        # Precompute newline-containing token ids once for PrefixTrieWORProcessor
        pieces = self.tok.batch_decode([[i] for i in range(len(self.tok))])
        self.nl_ids = {i for i, s in enumerate(pieces) if "\n" in s}

    # ------------------------------------------------------------------ prompts
    def chat(self, user, thinking=False):
        kw = {"enable_thinking": thinking} if "qwen3" in self.key.lower() else {}
        return self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                            add_generation_prompt=True, **kw)

    def n_tokens(self, text):
        n = self._tok_len_cache.get(text)
        if n is None:
            if len(self._tok_len_cache) > 8192:
                self._tok_len_cache.clear()
            n = len(self.tok(text, add_special_tokens=False)["input_ids"])
            self._tok_len_cache[text] = n
        return n

    # ------------------------------------------------------------------ generation
    @torch.no_grad()
    def generate(self, reqs):
        """Run many requests; requests with identical sampler settings are batched together."""
        out = [None] * len(reqs)
        groups = {}
        for i, r in enumerate(reqs):
            groups.setdefault(r.batch_key(), []).append(i)
        for _, idx in groups.items():
            idx.sort(key=lambda i: -reqs[i].max_new)            # similar lengths together
            kind = reqs[idx[0]].sampler.get("kind", "greedy")
            if kind == "dola" and str(self.device).startswith("cuda"):
                torch.cuda.empty_cache()
            max_bs = self.max_bs_dola if kind == "dola" else self.max_bs
            j = 0
            while j < len(idx):
                longest = max(1, reqs[idx[j]].max_new)
                plen = max(self.n_tokens(reqs[i].prompt) for i in idx[j:j + max_bs])
                bs = max(1, min(max_bs, self.max_batch_tokens // (plen + longest)))
                chunk = idx[j:j + bs]
                for i, resp in zip(chunk, self._run([reqs[i] for i in chunk])):
                    out[i] = resp
                j += bs
        return out

    def _dola_modules(self):
        backbone = getattr(self.model, "model", None)
        layers = getattr(backbone, "layers", None)
        norm_mod = getattr(backbone, "norm", None)
        lm_head = self.model.get_output_embeddings()
        if layers is None or norm_mod is None or lm_head is None:
            raise RuntimeError(f"DoLa layer hook unsupported for architecture {type(self.model)}")
        n_l = len(layers)
        # Candidate premature layers in upper half (Chuang et al., ICLR 2024 dynamic JSD bucket)
        cand_idx = sorted({max(0, n_l // 2), max(0, (2 * n_l) // 3), max(0, (5 * n_l) // 6)} - {n_l - 1})
        if not cand_idx:
            cand_idx = [max(0, n_l // 2)]
        return [layers[i] for i in cand_idx], norm_mod, lm_head

    def _run(self, reqs):
        enc = self.tok([r.prompt for r in reqs], return_tensors="pt", padding=True,
                       add_special_tokens=False).to(self.device)
        init_len = enc["input_ids"].shape[1]
        spec = reqs[0].sampler
        kind = spec.get("kind", "greedy")
        kw = dict(max_new_tokens=max(r.max_new for r in reqs), pad_token_id=self.tok.pad_token_id,
                  eos_token_id=sorted(self.eos))

        hook_handles = []
        try:
            if kind == "greedy":
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            else:
                dola_proc = None
                if kind == "dola":
                    cand_layers, norm_mod, lm_head = self._dola_modules()
                    state = {"hs": [None] * len(cand_layers)}

                    for slot, lyr in enumerate(cand_layers):
                        def _make_hook(idx):
                            def _capture(_mod, _inp, output):
                                hs = output[0] if isinstance(output, tuple) else output
                                state["hs"][idx] = hs[:, -1, :].detach()
                            return _capture

                        hook_handles.append(lyr.register_forward_hook(_make_hook(slot)))
                    dola_proc = DoLaProcessor(state, norm_mod, lm_head, alpha=spec.get("alpha", 0.1))

                wor_proc = None
                if any(r.wor_seen is not None for r in reqs):
                    tries = [build_wor_trie(self.tok, r.wor_seen or ()) for r in reqs]
                    wor_proc = PrefixTrieWORProcessor(self.tok, init_len, tries, self.nl_ids)

                procs = build_processor_list(spec, dola_bundle=dola_proc, wor_bundle=wor_proc)
                kw.update(do_sample=True, temperature=1.0, top_p=1.0, top_k=None,
                          logits_processor=procs)

            gen = self.model.generate(**enc, **kw)[:, init_len:].tolist()
        finally:
            for h in hook_handles:
                h.remove()

        res = []
        for r, row, mask in zip(reqs, gen, enc["attention_mask"].tolist()):
            n_prompt = max(0, sum(mask) - r.paid_prefix)
            row = row[:r.max_new]
            finished = False
            for k, t in enumerate(row):
                if t in self.eos:
                    row, finished = row[:k + 1], True
                    break
            text = self.tok.decode([t for t in row if t not in self.eos and t != self.tok.pad_token_id],
                                   skip_special_tokens=False)
            res.append(Response(text, n_prompt, len(row), finished))
        return res
