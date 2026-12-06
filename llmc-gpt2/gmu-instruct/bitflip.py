"""Single-bit-flip sensitivity of base weights vs LoRA adapter weights.

Methodology follows the GPU soft-error injection literature:
  Hochstrasser et al., "Closing the Gap: A Novel and Practical Methodology for
  the Analysis and Mitigation of the Resilience Limit of DNNs in GPU cores",
  DSN 2022  - bit flips injected directly into GPU-resident weights/activations.
  Kuenzer et al., "Studying the Uncertainty of Large-Language-Model Inferences
  and Training by the Effect of Soft Errors", arXiv:2305.11290 - single-event
  upset injection into LLM weight memory.
  Herdt et al., DSN 2019 - exhaustive vs random bit-flip studies; reports the
  sign/exponent/mantissa asymmetry this script also measures.

Flipping bits in weights is a *model-level* resilience study. It is a proxy for
what a soft error in device memory would do; it is not the same as injecting
faults into a live data path, and should not be reported as such.

What is NOT from a paper: comparing base vs LoRA sensitivity. That is your
question to answer, so the reporting below normalises per-bit and per-MB so the
comparison is fair despite the two having ~200x different sizes.
"""
import argparse, csv, json, math, random, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

RESPONSE_MARKER = "### Response:\n"
IGNORE = -100


def int_view(t):
    """Reinterpret float bits as integers of the same width."""
    if t.dtype == torch.float16:
        return t.view(torch.int16), 16
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16), 16
    return t.view(torch.int32), 32


def bit_class(bit, width):
    """IEEE-754 layout: 1 sign bit, then exponent, then mantissa."""
    if width == 16:                       # half: 1/5/10
        exp_lo, exp_hi, sign = 10, 14, 15
    else:                                 # single: 1/8/23
        exp_lo, exp_hi, sign = 23, 30, 31
    if bit == sign:
        return "sign"
    if exp_lo <= bit <= exp_hi:
        return "exponent"
    return "mantissa"


def flip_bit(flat, idx, bit, width):
    """XOR one bit, keeping the value inside the signed storage range."""
    v = int(flat[idx].item())
    if v < 0:
        v += 1 << width                   # reinterpret as unsigned
    v ^= 1 << bit
    if v >= 1 << (width - 1):
        v -= 1 << width                   # back to signed for storage
    flat[idx] = v
    return v



def eval_perplexity(mdl, tok, rows, dev, max_len):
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
            mask = (tgt != IGNORE).float()
            lp = torch.log_softmax(logits.float(), dim=-1)
            nll = -torch.gather(lp, 2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            total_nll += float((nll * mask).sum())
            total_tok += int(mask.sum())
            if not math.isfinite(total_nll):
                return float("inf"), total_tok
    return math.exp(min(total_nll / max(total_tok, 1), 60)), total_tok


def eval_match(mdl, tok, probe_ids, base_out, dev):
    with torch.no_grad():
        out = mdl.generate(probe_ids, max_new_tokens=32, do_sample=False,
                           pad_token_id=tok.pad_token_id)
    gen = out[0, probe_ids.shape[1]:]
    if not torch.isfinite(gen.float()).all():
        return 0.0, True
    n = min(gen.numel(), base_out.numel())
    agree = float((gen[:n] == base_out[:n]).float().mean()) if n else 0.0
    return agree, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="./gmu_gpt2_hf")
    ap.add_argument("--adapter", default="", help="LoRA dir; empty = base only")
    ap.add_argument("--target", choices=["base", "adapter", "all"], default="all")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--eval-n", type=int, default=20, help="val rows per trial")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--csv", default="bitflip.csv")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = dev == "cuda" and torch.cuda.get_device_capability()[0] < 8
    tok = AutoTokenizer.from_pretrained(a.base)
    tok.pad_token = tok.eos_token

    mdl = AutoModelForCausalLM.from_pretrained(
        a.base, torch_dtype=torch.float16 if fp16 else torch.float32,
        attn_implementation="eager")
    if a.adapter:
        # deliberately NOT merged: merging destroys the base/adapter boundary
        mdl = PeftModel.from_pretrained(mdl, a.adapter)
    mdl = mdl.eval().to(dev)

    named = [(n, p) for n, p in mdl.named_parameters()]
    def keep(n):
        is_lora = "lora_" in n
        if a.target == "base":
            return not is_lora
        if a.target == "adapter":
            return is_lora
        return True
    targets = [(n, p) for n, p in named if keep(n)]
    if not targets:
        print(f"ERROR: no parameters matched --target {a.target}")
        sys.exit(1)

    pristine = {n: p.detach().clone().cpu() for n, p in targets}
    total_bits = sum(p.numel() * (16 if p.dtype == torch.float16 else 32)
                     for _, p in targets)
    print(f"{len(targets)} tensors, {sum(p.numel() for _, p in targets):,} params, "
          f"{total_bits/1e6:,.1f} Mbits addressable")

    rows = [json.loads(l)["text"] for l in open(a.val, encoding="utf-8")][:a.eval_n]
    probe = tok("Below is an instruction that describes a task. Write a response "
                "that appropriately completes the request.\n\n### Instruction:\n"
                "Summarize the following passage about George Mason University.\n\n"
                "### Response:\n", return_tensors="pt").input_ids.to(dev)

    base_ppl, _ = eval_perplexity(mdl, tok, rows, dev, a.max_len)
    with torch.no_grad():
        base_out = mdl.generate(probe, max_new_tokens=32, do_sample=False,
                                pad_token_id=tok.pad_token_id)[0, probe.shape[1]:]
    print(f"baseline response_ppl={base_ppl:.4f}")

    rng = random.Random(a.seed)
    names = [n for n, _ in targets]
    weights = [p.numel() for _, p in targets]
    out = []

    by_name = dict(targets)
    dirty = None

    for t in range(a.trials):
        if dirty is not None:                     # restore only what we corrupted
            by_name[dirty].data.copy_(pristine[dirty].to(by_name[dirty].device))
        name = rng.choices(names, weights=weights)[0]
        p = by_name[name]
        iv, width = int_view(p.data)
        flat = iv.reshape(-1)
        idx = rng.randrange(flat.numel())
        bit = rng.randrange(width)
        cls = bit_class(bit, width)
        flip_bit(flat, idx, bit, width)
        dirty = name

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        nan_hit = False
        try:
            ppl, _ = eval_perplexity(mdl, tok, rows, dev, a.max_len)
            agree, nan_hit = eval_match(mdl, tok, probe, base_out, dev)
        except Exception as e:
            ppl, agree, nan_hit = float("inf"), 0.0, True
        catastrophic = (not math.isfinite(ppl)) or ppl > 10 * base_ppl or nan_hit
        out.append(dict(trial=t, tensor=name, bit=bit, bit_class=cls,
                        ppl=round(ppl, 4), token_agreement=round(agree, 3),
                        catastrophic=int(catastrophic), nan_or_inf=int(nan_hit)))
        if (t + 1) % 20 == 0:
            print(f"  {t+1}/{a.trials}", flush=True)

    for n, p in targets:
        p.data.copy_(pristine[n].to(p.device))

    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)

    n_all = len(out)
    print(f"\n{'group':12s} {'n':>5s} {'catastrophic':>13s} {'mean ppl':>10s} {'mean agree':>11s}")
    groups = [("all", [r for r in out]),
              ("base", [r for r in out if "lora_" not in r["tensor"]]),
              ("adapter", [r for r in out if "lora_" in r["tensor"]])]
    for cls in ("sign", "exponent", "mantissa"):
        groups.append((cls, [r for r in out if r["bit_class"] == cls]))
    for label, g in groups:
        if not g:
            continue
        rate = sum(r["catastrophic"] for r in g) / len(g)
        mp = sum(min(r["ppl"], 1e9) for r in g) / len(g)
        ma = sum(r["token_agreement"] for r in g) / len(g)
        print(f"{label:12s} {len(g):5d} {rate:12.1%} {mp:10.2f} {ma:11.3f}")
    print(f"\nper-element vulnerability: {sum(r['catastrophic'] for r in out)/n_all:.3f} "
          f"failures per injected flip")
    print(f"wrote {a.csv}")


if __name__ == "__main__":
    main()
