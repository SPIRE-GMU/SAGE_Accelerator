"""Build an instruction-tuning set: Alpaca 52k + GMU domain instructions.

Sources
  - Stanford Alpaca instruction set: Taori et al., 2023 (52k self-instruct pairs)
  - Self-Instruct template generation: Wang et al., arXiv:2212.10560
  - LIMA (small, high-quality instruction sets suffice): Zhou et al., arXiv:2305.11206

Output: data/train.jsonl, data/val.jsonl  with {"text": <templated string>}
"""
import json, os, random, re, sys

MAX_CTX = 1024          # GPT-2 hard limit (Radford et al. 2019)
VAL_FRACTION = 0.02
SEED = 1234

# Alpaca-style prompt. Deliberately plain text: GPT-2's tokenizer has no chat
# special tokens, so templating must be done in the string itself.
TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)
TEMPLATE_NOINPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n{output}"
)


def render(instruction, inp, output):
    if inp.strip():
        return TEMPLATE.format(instruction=instruction, input=inp, output=output)
    return TEMPLATE_NOINPUT.format(instruction=instruction, output=output)


def load_alpaca():
    """Stanford Alpaca 52k via HF datasets; skipped gracefully if offline."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("  datasets not installed - skipping Alpaca")
        return []
    try:
        ds = load_dataset("vicgalle/alpaca-gpt4", split="train")
    except Exception as e:
        print(f"  could not fetch Alpaca ({type(e).__name__}). Offline? Skipping.")
        return []
    rows = []
    for r in ds:
        rows.append(render(r.get("instruction", ""), r.get("input", ""), r.get("output", "")))
    print(f"  alpaca: {len(rows):,} examples")
    return rows


def load_gmu(txt_path):
    """Templated QA pairs built from the scraped GMU corpus.

    Each block becomes a 'summarise / restate the passage' example. This is the
    cheap, honest version of Self-Instruct: no teacher model, so the instruction
    is a fixed template and the target is drawn from the passage itself.
    """
    if not os.path.exists(txt_path):
        print(f"  no GMU file at {txt_path} - skipping")
        return []
    text = open(txt_path, encoding="utf-8", errors="replace").read()
    rows, kept, skipped = [], 0, 0
    for block in text.split("\n\n"):
        block = re.sub(r"\s+", " ", block).strip()
        if len(block) < 240 or len(block) > 1400:
            continue                      # too short to summarise, or would not fit
        if not block.endswith("."):
            continue                      # likely a nav fragment or heading
        instruction = "Summarize the following passage about George Mason University."
        output = block
        s = render(instruction, "", output)
        # rough token budget: GPT-2 averages ~4 chars/token
        if len(s) > MAX_CTX * 4:
            skipped += 1
            continue
        rows.append(s)
        kept += 1
        if kept >= 20000:
            break
    print(f"  gmu: {kept:,} examples ({skipped:,} dropped for length)")
    return rows


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)

    gmu_path = sys.argv[1] if len(sys.argv) > 1 else "text-content-extended.txt"
    print("building instruction set")
    rows = load_gmu(gmu_path) + load_alpaca()
    if not rows:
        print("ERROR: no examples produced")
        sys.exit(1)

    random.Random(SEED).shuffle(rows)
    n_val = max(200, int(len(rows) * VAL_FRACTION))

    for name, part in (("train.jsonl", rows[n_val:]), ("val.jsonl", rows[:n_val])):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps({"text": r}) + "\n")
        print(f"  wrote {name}: {len(part):,} rows")

    print(f"\ntotal {len(rows):,} examples. GMU-only training is fine; Alpaca just")
    print("adds general instruction shape. Note GMU dominates if you scraped a lot.")


if __name__ == "__main__":
    main()
