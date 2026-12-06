"""Latency and throughput sweep for base and base+LoRA.

Reports, per (batch, prompt_len, gen_len) point:
  prefill_ms      one forward pass over the prompt
  ttft_ms         time to first generated token (streamed)
  decode_tps      generated tokens / decode wall time
  tok_p50/p95_ms  per-token latency distribution
  peak_mem_mb

Greedy decoding (do_sample=False) so runs are deterministic and comparable.
"""
import argparse, csv, threading, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from peft import PeftModel


def load(base, adapter, fp16):
    mdl = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.float16 if fp16 else torch.float32,
        attn_implementation="eager")
    if adapter:
        mdl = PeftModel.from_pretrained(mdl, adapter).merge_and_unload()
    return mdl.eval()


def timed_generate(mdl, tok, ids, n_new):
    """Returns (prefill_ms, ttft_ms, decode_s, per_token_ms[])."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        mdl(ids)                                # prefill only
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000

    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(input_ids=ids, streamer=streamer, max_new_tokens=n_new,
                  do_sample=False, pad_token_id=tok.pad_token_id)
    worker = threading.Thread(target=mdl.generate, kwargs=kwargs)
    t1 = time.perf_counter()
    worker.start()

    stamps, seen = [], 0
    for piece in streamer:
        now = (time.perf_counter() - t1) * 1000
        stamps.append(now)
        seen += len(piece)
    worker.join()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    decode_s = time.perf_counter() - t1

    ttft_ms = stamps[0] if stamps else float("nan")
    per_tok = [stamps[0]] + [stamps[i] - stamps[i - 1] for i in range(1, len(stamps))]
    return prefill_ms, ttft_ms, decode_s, per_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="./gmu_gpt2_hf")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--batches", default="1,2,4,8")
    ap.add_argument("--prompt-lens", default="32,128,512")
    ap.add_argument("--gen-len", type=int, default=64)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--csv", default="bench.csv")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = dev == "cuda" and torch.cuda.get_device_capability()[0] < 8
    tok = AutoTokenizer.from_pretrained(a.base)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    mdl = load(a.base, a.adapter, fp16).to(dev)
    vocab = tok.vocab_size

    rows = []
    for B in [int(x) for x in a.batches.split(",")]:
        for P in [int(x) for x in a.prompt_lens.split(",")]:
            if P * B > 4096:
                continue
            ids = torch.randint(1000, vocab, (B, P), device=dev)
            # warm up cuBLASLt / allocator once per shape
            timed_generate(mdl, tok, ids, 4)

            pre, ttft, tps, p50, p95 = [], [], [], [], []
            for _ in range(a.iters):
                pf, tf, ds, pt = timed_generate(mdl, tok, ids, a.gen_len)
                pre.append(pf); ttft.append(tf)
                tps.append((B * a.gen_len) / ds)
                if pt:
                    s = sorted(pt)
                    p50.append(s[len(s) // 2]); p95.append(s[min(len(s) - 1, int(len(s) * .95))])
            pre_s, tf_s = sorted(pre), sorted(ttft)
            mem = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0.0
            row = dict(model=a.adapter or "base", batch=B, prompt_tok=P, gen_tok=a.gen_len,
                       prefill_ms=round(pre_s[len(pre_s)//2], 2),
                       ttft_ms=round(tf_s[len(tf_s)//2], 2),
                       decode_tps=round(sum(tps)/len(tps), 2),
                       tok_p50_ms=round(sum(p50)/len(p50), 2) if p50 else "",
                       tok_p95_ms=round(sum(p95)/len(p95), 2) if p95 else "",
                       peak_mem_mb=round(mem, 1))
            rows.append(row)
            print(f"B={B:2d} P={P:4d}  prefill={row['prefill_ms']:8.2f}ms  "
                  f"ttft={row['ttft_ms']:8.2f}ms  decode={row['decode_tps']:7.2f}tok/s  "
                  f"p95={row['tok_p95_ms']}ms")

    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {a.csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
