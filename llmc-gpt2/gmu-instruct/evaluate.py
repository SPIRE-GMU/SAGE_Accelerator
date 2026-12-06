"""Offline metrics on a held-out instruction set.

Reports, for base and base+adapter:
  response_ppl   - perplexity over response tokens only (prompt masked with -100).
                   This is the number that should improve after tuning.
  gen_tok_s      - decode throughput at a fixed generation length
  prefill_ms     - one forward pass over a fixed-length prompt
  peak_mem_mb    - max allocated CUDA memory

Perplexity on the completion only is the standard SFT quality proxy; see
InstructGPT (Ouyang et al., arXiv:2203.02155) for the masked-loss formulation.
"""
import argparse, json, math, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

RESPONSE_MARKER = "### Response:\n"
IGNORE = -100


def load(path, adapter, fp16):
    mdl = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float16 if fp16 else torch.float32,
        attn_implementation="eager")
    if adapter:
        mdl = PeftModel.from_pretrained(mdl, adapter).merge_and_unload()
    return mdl.eval()


def response_perplexity(mdl, tok, rows, dev, max_len):
    total_nll, total_tok = 0.0, 0
    with torch.no_grad():
        for text in rows:
            ids = tok(text, truncation=True, max_length=max_len,
                      add_special_tokens=False)["input_ids"]
            prompt = text.split(RESPONSE_MARKER)[0] + RESPONSE_MARKER
            plen = min(len(tok(prompt, add_special_tokens=False)["input_ids"]), len(ids) - 1)
            x = torch.tensor([ids], device=dev)
            y = torch.tensor([ids], device=dev)
            y[0, :plen] = IGNORE
            logits = mdl(x).logits[:, :-1, :]
            tgt = y[:, 1:]
            mask = tgt != IGNORE
            lp = torch.log_softmax(logits.float(), dim=-1)
            nll = -torch.gather(lp, 2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            total_nll += float((nll * mask).sum())
            total_tok += int(mask.sum())
    if total_tok == 0:
        return float("nan"), 0
    return math.exp(total_nll / total_tok), total_tok


def throughput(mdl, tok, dev, prompt, n_new, iters=5):
    ids = tok(prompt, return_tensors="pt").input_ids.to(dev)

    with torch.no_grad():
        mdl(ids)                                  # warm up
        if dev == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        with torch.no_grad():
            mdl(ids)
        if dev == "cuda":
            torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1000

        best = float("inf")
        for _ in range(iters):
            t1 = time.perf_counter()
            with torch.no_grad():
                out = mdl.generate(ids, max_new_tokens=n_new, do_sample=False,
                                   pad_token_id=tok.pad_token_id)
            if dev == "cuda":
                torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t1)
    gen = out.shape[1] - ids.shape[1]
    mem = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0.0
    return prefill_ms, gen / best, gen, mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="./gmu_gpt2_hf")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=1024)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = dev == "cuda" and torch.cuda.get_device_capability()[0] < 8
    tok = AutoTokenizer.from_pretrained(a.base)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    rows = [json.loads(l)["text"] for l in open(a.val, encoding="utf-8")][:a.limit]
    probe = "Summarize the following passage about George Mason University."

    configs = [("base", "")]
    if a.adapter:
        configs.append(("base+adapter", a.adapter))

    for name, ad in configs:
        mdl = load(a.base, ad, fp16)
        ppl, n = response_perplexity(mdl, tok, rows, dev, a.max_len)
        pre, tps, gen, mem = throughput(mdl, tok, dev, probe, a.max_new)
        print(f"{name:14s} response_ppl={ppl:8.3f} (n={n:,} tok)  "
              f"prefill={pre:7.1f}ms  decode={tps:6.2f} tok/s  "
              f"gen={gen}  peak_mem={mem:.0f}MB")
        del mdl
        if dev == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
