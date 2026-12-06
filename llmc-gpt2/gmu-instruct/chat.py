"""Interactive chat harness with per-turn metrics.

Prompt format is the Alpaca template (Taori et al. 2023). History is kept in a
plain message list and re-rendered each turn, then trimmed from the oldest turn
so the whole prompt fits GPT-2's 1024-token window.

Metrics per turn, matching the agreed benchmark plan:
  prefill_ms - one forward pass over the prompt
  ttft_ms    - time to first generated token (streamed)
  decode_tps - generated tokens / decode wall time
  prompt_tok / gen_tok / peak_mem_mb
"""
import argparse, threading, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from peft import PeftModel

TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n"
)
MAX_CTX = 1024            # GPT-2 positional embedding limit


def build_prompt(history):
    """Render turns into one instruction block, newest-first until it fits."""
    kept = []
    for turn in reversed(history):
        trial = [turn] + kept
        body = "\n\n".join(f"{role}: {text}" for role, text in trial)
        probe = TEMPLATE.format(instruction=body)
        if len(probe) > (MAX_CTX - 128) * 4:      # ~4 chars/token, keep 128 to answer
            break
        kept = trial
    body = "\n\n".join(f"{role}: {text}" for role, text in kept)
    return TEMPLATE.format(instruction=body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="./gmu_gpt2_hf")
    ap.add_argument("--adapter", default="", help="blank = base model only")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=50)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = dev == "cuda" and torch.cuda.get_device_capability()[0] < 8

    tok = AutoTokenizer.from_pretrained(a.base)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"                     # correct for batched generation

    mdl = AutoModelForCausalLM.from_pretrained(
        a.base, torch_dtype=torch.float16 if fp16 else torch.float32,
        attn_implementation="eager")
    if a.adapter:
        mdl = PeftModel.from_pretrained(mdl, a.adapter)
        mdl = mdl.merge_and_unload()              # faster decode, same output
    mdl.to(dev).eval()

    stop_ids = [tok.eos_token_id]
    if a.adapter:
        print(f"base={a.base}  adapter={a.adapter}")
    else:
        print(f"base={a.base}  adapter=NONE (this is the un-tuned model)")
    print("type 'reset' to clear history, 'quit' to exit\n")

    history = []
    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        if user.lower() in {"quit", "exit"}:
            break
        if user.lower() == "reset":
            history.clear()
            print("  history cleared")
            continue

        history.append(("User", user))
        prompt = build_prompt(history)
        ids = tok(prompt, return_tensors="pt", truncation=True,
                  max_length=MAX_CTX - a.max_new).input_ids.to(dev)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        # ---- prefill: a single forward pass over the prompt ----
        t0 = time.perf_counter()
        with torch.no_grad():
            model_inputs = mdl.prepare_inputs_for_generation(ids, past_key_values=None)
            mdl(**model_inputs)
        if dev == "cuda":
            torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1000

        # ---- decode: stream so ttft is measurable ----
        streamer = TextIteratorStreamer(tok, skip_prompt=True,
                                        skip_special_tokens=True)
        kwargs = dict(
            input_ids=ids, streamer=streamer,
            max_new_tokens=a.max_new,
            do_sample=a.temp > 0, temperature=max(a.temp, 1e-5),
            top_p=a.top_p, top_k=a.top_k,
            eos_token_id=stop_ids, pad_token_id=tok.pad_token_id,
            repetition_penalty=1.1,
        )
        worker = threading.Thread(target=mdl.generate, kwargs=kwargs)
        worker.start()

        t_start = None
        pieces = []
        for chunk in streamer:
            if t_start is None:
                t_start = time.perf_counter()
            pieces.append(chunk)
            print(chunk, end="", flush=True)
        worker.join()
        if dev == "cuda":
            torch.cuda.synchronize()
        t_end = time.perf_counter()

        reply = "".join(pieces).strip()
        print()
        history.append(("Assistant", reply))

        with torch.no_grad():
            enc_len = len(tok(reply, add_special_tokens=False)["input_ids"])
        ttft = (t_start - t0) * 1000 if t_start else float("nan")
        decode_s = (t_end - t_start) if t_start else float("nan")
        mem = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0.0

        print(f"  prompt_tok={ids.shape[1]}  gen_tok={enc_len}  "
              f"prefill={prefill_ms:.1f}ms  ttft={ttft:.1f}ms  "
              f"decode={enc_len / decode_s:.1f}tok/s  peak_mem={mem:.0f}MB\n")


if __name__ == "__main__":
    main()
