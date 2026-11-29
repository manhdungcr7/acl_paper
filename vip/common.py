"""Models, prompt templates, token accounting and small utilities shared by all experiments."""
import json
import os
import re
import unicodedata

import torch

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
MODELS = {
    # training-stage chain (E2)
    "olmo2-base": "allenai/OLMo-2-1124-7B",
    "olmo2-sft": "allenai/OLMo-2-1124-7B-SFT",
    "olmo2-dpo": "allenai/OLMo-2-1124-7B-DPO",
    "olmo2-instruct": "allenai/OLMo-2-1124-7B-Instruct",
    # second family (E2) and enumeration models (E1, E3)
    "qwen3-8b-base": "Qwen/Qwen3-8B-Base",
    "qwen3-8b": "Qwen/Qwen3-8B",
    # second training-stage chain (E2, RQ3): Llama-3.1-8B base -> Tulu 3 SFT -> DPO -> RL
    "llama31-8b-base": "meta-llama/Llama-3.1-8B",   # gated: needs an HF token with access
    "tulu3-sft": "allenai/Llama-3.1-Tulu-3-8B-SFT",
    "tulu3-dpo": "allenai/Llama-3.1-Tulu-3-8B-DPO",
    "tulu3-rl": "allenai/Llama-3.1-Tulu-3-8B",
    "qwen3-14b": "Qwen/Qwen3-14B",          # loaded in 4-bit on T4s
    "qwen3-32b": "Qwen/Qwen3-32B",          # larger model: run later on an A100 (Colab Pro / Modal)
    # tiny model for smoke tests
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
}
CHAT_MODELS = {"olmo2-sft", "olmo2-dpo", "olmo2-instruct", "tulu3-sft", "tulu3-dpo", "tulu3-rl",
               "qwen3-8b", "qwen3-14b", "qwen3-32b", "qwen3-0.6b"}
FOUR_BIT = {"qwen3-14b"}


def load_model(key, max_gpu_mem="14GiB"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = MODELS.get(key, key)
    tok = AutoTokenizer.from_pretrained(name)
    if tok.chat_template is None and key in CHAT_MODELS:
        raise ValueError(f"{key} has no chat template")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    import transformers
    major = int(transformers.__version__.split(".")[0])
    kw = dict(low_cpu_mem_usage=True)
    kw["dtype" if major >= 5 else "torch_dtype"] = torch.float16
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        kw["device_map"] = "auto"
        kw["max_memory"] = {i: max_gpu_mem for i in range(n)}
    if key in FOUR_BIT:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    model.eval()
    return model, tok


def model_device(model):
    return next(model.parameters()).device


# ---------------------------------------------------------------------------
# Token accounting: one "token evaluation" = one token run through the model,
# counted per sequence (prompt or generation). Cached prefixes are not recounted.
# ---------------------------------------------------------------------------
class TokenCounter:
    def __init__(self):
        self.n = 0

    def add(self, k):
        self.n += int(k)


# ---------------------------------------------------------------------------
# Prompt templates.
#   List slot convention: a list is written as "-" " item\n" "-" " item\n" ...;
#   an answer is scored/generated as the continuation " <answer>\n", so the slot
#   is token-identical across streams.
# ---------------------------------------------------------------------------
PLAIN_LIST_SHOTS = (
    "Q: Who are some rivers in Germany?\nA:\n- Rhine\n- Elbe\n- Danube\n\n"
    "Q: Name some planets of the Solar System.\nA:\n- Mars\n- Jupiter\n- Venus\n\n"
)
PLAIN_VAL_SHOTS = (
    "Question: Who are some rivers in Germany?\nProposed answer: Elbe\n"
    "Is the proposed answer correct? Yes\n\n"
    "Question: Name some planets of the Solar System.\nProposed answer: Ganymede\n"
    "Is the proposed answer correct? No\n\n"
)
LIST_INSTRUCTION = ("List as many different correct answers as you can, one per line, "
                    "each line starting with '- '. Give only the names.")


def chat_prefix(tok, user_msg, thinking=False):
    msgs = [{"role": "user", "content": user_msg}]
    kw = {}
    if "qwen3" in (tok.name_or_path or "").lower():
        kw["enable_thinking"] = thinking
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


def list_prefix(tok, question, mode, items=()):
    """Text up to (and including) the '-' that opens the next list item."""
    done = "".join(f" {it}\n-" for it in items)
    if mode == "plain":
        return PLAIN_LIST_SHOTS + f"Q: {question}\nA:\n-" + done
    return chat_prefix(tok, f"{question}\n{LIST_INSTRUCTION}") + "-" + done


def validator_parts(tok, question, mode):
    """Return (shared_prefix, suffix_template) so that prompt = prefix + ' <answer>' + suffix."""
    if mode == "plain":
        return (PLAIN_VAL_SHOTS + f"Question: {question}\nProposed answer:",
                "\nIs the proposed answer correct?")
    head = f"Question: {question}\nProposed answer:"
    tail = ("\nIs the proposed answer a correct answer to the question? "
            "Reply with only Yes or No.")
    full = chat_prefix(tok, head + " @@ANSWER@@" + tail)
    pre, post = full.split(" @@ANSWER@@")
    return pre, post


def yes_no_ids(tok, mode):
    def first(s):
        return tok(s, add_special_tokens=False)["input_ids"][0]
    if mode == "plain":
        return first(" Yes"), first(" No")
    return first("Yes"), first("No")


def add_special(tok, mode):
    """Plain prompts get the tokenizer's BOS (if any); chat prompts already contain specials."""
    return mode == "plain"


# ---------------------------------------------------------------------------
# Answer normalization and parsing
# ---------------------------------------------------------------------------
def norm(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\([^)]*\)", " ", s.lower())
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_list(text):
    out = []
    for line in text.split("\n"):
        line = line.strip()
        line = re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", line)
        line = re.sub(r"\s*\((?:probability|p)\s*[:=][^)]*\)\s*$", "", line, flags=re.I)
        line = line.strip(" .;:*")
        if 0 < len(line) <= 120:
            out.append(line)
    return out


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def append_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def done_keys(path, key="qid"):
    if not os.path.exists(path):
        return set()
    return {r[key] for r in load_jsonl(path)}
