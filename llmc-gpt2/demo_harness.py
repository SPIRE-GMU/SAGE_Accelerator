#!/usr/bin/env python3
"""Software-only inference benchmark for the llmc-gpt2 LoRA offload harness.

Three subcommands:
  --benchmark   run 6 held-out GMU prompts through Base / Parallel adapter /
                LoRA mock and print a table + write demo_results.csv
  --chat        interactive side-by-side Base / Parallel / LoRA answers
  --hw-check    non-blocking look at the FPGA device and RDMA tools

Measurement definitions (all produced by ./inference_adapter):
  prompt_tok  P = number of prompt tokens.
  gen_tok     N = number of newly generated tokens before an early stop.
  ttft_ms     Wall time from process start through prompt prefill and the
              first sampled token: t_first - t_start.
  decode_tok_s Throughput excluding the first token:
                  (N - 1) / ((t_end - t_first) / 1000)
              because the first token is produced by a single step off the
              prefill logits, while the remaining N-1 use the decode loop.
  ppl         Answer-only perplexity over the M reference tokens y_i at
              positions P+i. With z = logits row P+i-1:
                  CE_i = logsumexp(z) - z[y_i]
                  PPL  = exp((1/M) * sum_i CE_i)
              Prompt tokens are never scored; ppl is n/a without a reference.

Corpus provenance: benchmark prompts and references come from
dev/data/gmuinstr/gmu_val.bin, the held-out *instruction* split. The checked-in
parallel adapter was trained (per shell history) on dev/data/gmudata, which is
raw GMU prose, so these instruction prompts are out of distribution for it.
The LoRA path is a mock: B ~ N(0, 0.02^2), A = 0 by harness specification, so
DeltaW = (alpha/r) * B * A = 0 and its logits equal Base up to numerical noise
until A is trained. Identical LoRA/Base numbers are expected, not a bug.

Tokenization: llmc/tokenizer.h is decode-only (no merge ranks), so the C++
binary cannot encode text. This script tokenizes with HF GPT2TokenizerFast and
passes exact ids via --ids / --ref-ids.
"""

# These two must run before transformers/tokenizers is imported: tokenizers
# emits a fork-safety warning if its Rust thread pool survives a fork, and
# transformers 4.44 raises FutureWarning when loading the GPT-2 tokenizer.
import os
import warnings

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=FutureWarning)

import argparse
import array
import csv
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(BASE_DIR, "inference_adapter")
MODEL = os.path.join(BASE_DIR, "gpt2_124M_bf16.bin")
ADAPTER = os.path.join(BASE_DIR, "out_adapter", "adapter_params_00001000.bin")
VAL_BIN = os.path.join(BASE_DIR, "dev", "data", "gmuinstr", "gmu_val.bin")
CSV_PATH = os.path.join(BASE_DIR, "demo_results.csv")
# The RDMA/FFN clients are built one directory up, alongside the kernel module.
CLIENT_DIR = os.path.abspath(os.path.join(BASE_DIR, os.pardir, "client-applications"))
RDMA_TOOLS = ("rdma-cuda-h2c-perf", "rdma-cuda-c2h-perf", "ffn")

MODES = [
    ("base", "Base"),
    ("parallel", "Parallel Adapter (trained)"),
    ("lora", "LoRA Mock (r=32)"),
]

# ----------------------------------------------------------------------------
# Terminal styling. ANSI escapes are emitted only when stdout is a real
# terminal, so pipes, tee and redirected logs stay plain text and the CSV stays
# machine-readable. FORCE_COLOR=1 overrides the check (useful when the demo runs
# behind a wrapper), NO_COLOR=1 disables it.
# ----------------------------------------------------------------------------
def _color_enabled():
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return sys.stdout.isatty()


if _color_enabled():
    BOLD, DIM = "\033[1m", "\033[2m"
    CYAN, GREEN, YELLOW, RESET = "\033[36m", "\033[32m", "\033[33m", "\033[0m"
else:
    BOLD = DIM = CYAN = GREEN = YELLOW = RESET = ""

RULE = "\u2500" * 72      # light horizontal: per-prompt divider
HEAVY = "\u2550" * 72     # double horizontal: banner frame


def badge(label):
    """Short color-coded badge so a mode is identifiable at a glance."""
    if label.startswith("Base"):
        return CYAN + BOLD + "[BASE GPT-2]" + RESET
    if label.startswith("Parallel"):
        return GREEN + BOLD + "[PARALLEL ADAPTER]" + RESET
    return YELLOW + BOLD + "[LORA MOCK r=32]" + RESET


def banner(title, rows, foot=None):
    """Framed config header: double rules outside, light rule under the title."""
    print(DIM + HEAVY + RESET)
    print(BOLD + title + RESET)
    print(DIM + RULE + RESET)
    if rows:
        width = max(len(k) for k, _ in rows)
        for k, v in rows:
            print("  " + BOLD + k.ljust(width) + RESET + " = " + v)
    if foot:
        print(DIM + RULE + RESET)
        print("  " + DIM + foot + RESET)
    print(DIM + HEAVY + RESET)


def metric_line(m):
    """One aligned metrics line; fixed widths make the three modes stack evenly."""
    return ("  P=%-4d N=%-4d TTFT=%8.2f ms  decode=%6.2f tok/s  total=%9.2f ms  "
            "PPL=%s" % (m["prompt_tok"], m["gen_tok"], m["ttft_ms"],
                        m["decode_tok_s"], m["total_ms"], fmt_ppl(m["ppl"])))


METRICS_RE = re.compile(
    r"METRICS mode=(\S+) backend=(\S+) prompt_tok=(\d+) gen_tok=(\d+) "
    r"ttft_ms=([\d.]+) decode_tok_s=([\d.]+) total_ms=([\d.]+) ppl=(\S+)"
)
RESPONSE_RE = re.compile(r"=== RESPONSE START ===\n(.*)\n=== RESPONSE END ===", re.S)


def load_tokenizer():
    try:
        from transformers import GPT2TokenizerFast
    except ImportError:
        sys.exit("transformers is not importable; run inside gmu-instruct/venv")
    try:
        # clean_up_tokenization_spaces=False is what transformers 4.45 will
        # default to; passing it removes the warning at the source rather than
        # only hiding it.
        return GPT2TokenizerFast.from_pretrained("gpt2",
                                                 clean_up_tokenization_spaces=False)
    except Exception as exc:
        sys.exit("Could not load HF gpt2 tokenizer: %s" % exc)


def read_val_pairs(tok, limit=6):
    """Decode dev/data/gmuinstr/gmu_val.bin and return (question, answer) pairs.

    Layout: 1024-byte header followed by little-endian uint16 GPT-2 token ids.
    Documents are separated by <|endoftext|> (50256). Each document is
    'User: <question>\\nAssistant: <answer>'.
    """
    with open(VAL_BIN, "rb") as f:
        blob = f.read()
    ids = array.array("H")
    ids.frombytes(blob[1024:])
    if sys.byteorder != "little":
        ids.byteswap()

    docs, cur = [], []
    for t in ids:
        if t == 50256:
            if cur:
                docs.append(cur)
                cur = []
        else:
            cur.append(t)
    if cur:
        docs.append(cur)

    pairs, seen = [], set()
    for doc in docs:
        text = tok.decode(doc, skip_special_tokens=True)
        m = re.match(r"\s*User:\s*(.*?)\s*Assistant:\s*(.*)\s*$", text, re.S)
        if not m:
            continue
        q, a = m.group(1).strip(), m.group(2).strip()
        # Skip empty/short answers and duplicates; keep prompt+reference modest
        # so one benchmark pass stays fast on the Xavier.
        if len(q) < 8 or len(a.split()) < 3 or q in seen:
            continue
        if len(tok.encode(a)) > 160:
            continue
        seen.add(q)
        pairs.append((q, a))
        if len(pairs) >= limit:
            break
    return pairs


def check_ready():
    for path in (BIN, MODEL, VAL_BIN):
        if not os.path.exists(path):
            sys.exit("Missing %s (build with: make inference_adapter PRECISION=BF16)" % path)
    if not os.access(BIN, os.X_OK):
        sys.exit("%s is not executable" % BIN)


def run_model(mode, prompt_ids, ref_ids=None, gen=48, max_len=1024,
              greedy=True, seed=1337, timeout=1800, adapter=None,
              pad=0, rep_penalty=1.0):
    """Invoke the C++ harness with exact token ids and parse its stdout."""
    with tempfile.TemporaryDirectory(dir=BASE_DIR) as td:
        pf = os.path.join(td, "prompt_ids.txt")
        with open(pf, "w") as f:
            f.write(" ".join(str(x) for x in prompt_ids))
        cmd = [BIN, "-e", MODEL, "-m", mode, "--ids", pf,
               "-g", str(gen), "-t", str(max_len), "-s", str(seed)]
        if ref_ids:
            rf = os.path.join(td, "ref_ids.txt")
            with open(rf, "w") as f:
                f.write(" ".join(str(x) for x in ref_ids))
            cmd += ["--ref-ids", rf]
        if mode == "parallel":
            cmd += ["-a", adapter or ADAPTER]
        elif mode == "lora":
            # alpha/r = 1.0 keeps the mock at scale 1; A = 0 => DeltaW = 0.
            cmd += ["-r_rank", "32", "-alpha", "32", "--backend", "gpu_mock"]
        if greedy:
            cmd.append("--greedy")
        # --pad forces an identical padded forward length in every mode, so
        # total_ms is not contaminated by mode-specific padding.
        if pad:
            cmd += ["--pad", str(pad)]
        # rho > 1 rescales already-seen logits: z/rho if z>0, z*rho if z<=0.
        if rep_penalty and abs(rep_penalty - 1.0) > 1e-9:
            cmd += ["--rep_penalty", "%.4f" % rep_penalty]

        try:
            proc = subprocess.run(cmd, cwd=BASE_DIR, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, timeout=timeout,
                                  universal_newlines=True)
        except subprocess.TimeoutExpired:
            raise RuntimeError("timeout after %ds: %s" % (timeout, " ".join(cmd)))
        if proc.returncode != 0:
            raise RuntimeError("exit %d\nstderr:\n%s" %
                               (proc.returncode, proc.stderr[-2000:]))

        out = proc.stdout
        m = METRICS_RE.search(out)
        r = RESPONSE_RE.search(out)
        if not m:
            raise RuntimeError("no METRICS line\nstdout tail:\n%s" % out[-2000:])
        metrics = {
            "mode": m.group(1),
            "backend": m.group(2),
            "prompt_tok": int(m.group(3)),
            "gen_tok": int(m.group(4)),
            "ttft_ms": float(m.group(5)),
            "decode_tok_s": float(m.group(6)),
            "total_ms": float(m.group(7)),
            "ppl": None if m.group(8) == "n/a" else float(m.group(8)),
        }
        metrics["answer"] = r.group(1).strip() if r else ""
        metrics["stderr"] = proc.stderr
        return metrics


def fmt_ppl(v):
    return "n/a" if v is None else "%.3f" % v


def bench(args):
    check_ready()
    tok = load_tokenizer()
    pairs = read_val_pairs(tok, limit=args.prompts)
    if not pairs:
        sys.exit("No usable User/Assistant pairs decoded from %s" % VAL_BIN)

    adapter = os.path.abspath(args.adapter)
    if not os.path.exists(adapter) and args.with_parallel:
        sys.exit("Missing adapter %s" % adapter)
    # Label the adapter by its training-output folder, e.g. out_adapter_instr.
    tag = os.path.basename(os.path.dirname(adapter)) or "adapter"
    modes = []
    if args.with_parallel:
        modes = [("base", "Base"), ("parallel", "Parallel Adapter (%s)" % tag),
                 ("lora", "LoRA Mock (r=32)")]
    else:
        modes = [("base", "Base"), ("lora", "LoRA Mock (r=32)")]

    banner("GMU SAGE LoRA-offload benchmark",
           [("Corpus", "%s  (held-out gmuinstr split)" % VAL_BIN),
            ("Adapter", adapter),
            ("Matched Pad", ("%d tokens" % args.pad) if args.pad
             else "auto (64; 4096/r for parallel)"),
            ("Rep Penalty rho", "%.4f" % args.rep_penalty),
            ("Decoding", "greedy, max_new_tokens=%d" % args.gen)],
           foot="LoRA Mock: dW = (alpha/r) B A = 0 because A is zero-initialised, "
                "so its logits equal Base.")
    print()
    print("  " + DIM + "Answer PPL = exp(mean cross-entropy over reference tokens only; "
                      "prompt tokens are never scored)." + RESET)
    print("  " + DIM + "Repetition penalty is sign-preserving: z/rho if z>0, z*rho if z<=0." + RESET)

    header = ("#", "Prompt", "Mode", "P", "N", "TTFT ms", "Dec tok/s",
              "Total ms", "Ans PPL")
    rows = []
    for idx, (q, a) in enumerate(pairs, 1):
        prompt = "User: %s\nAssistant:" % q
        pids = tok.encode(prompt)
        rids = tok.encode(" " + a)
        print()
        print(DIM + RULE + RESET)
        print(BOLD + "Prompt %d/%d:" % (idx, len(pairs)) + RESET + " " + q)
        print(DIM + RULE + RESET)
        for mode, label in modes:
            m = run_model(mode, pids, rids, gen=args.gen, max_len=args.t,
                          adapter=adapter, pad=args.pad,
                          rep_penalty=args.rep_penalty)
            rows.append((idx, q, label, m))
            print()
            print(badge(label))
            print(metric_line(m))
            print("      Output: %s" % (one_line(m["answer"])[:220] or "(empty)"))
        print()
        print(DIM + RULE + RESET)

    print_table(header, rows)
    csv_path = args.csv or CSV_PATH
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt_idx", "prompt", "mode", "prompt_tok", "gen_tok",
                    "ttft_ms", "decode_tok_s", "total_ms", "answer_ppl", "answer"])
        for idx, q, label, m in rows:
            w.writerow([idx, q, label, m["prompt_tok"], m["gen_tok"],
                        "%.6f" % m["ttft_ms"], "%.6f" % m["decode_tok_s"],
                        "%.6f" % m["total_ms"],
                        "" if m["ppl"] is None else "%.6f" % m["ppl"],
                        m["answer"]])
    print("Wrote %s" % csv_path)


def one_line(s):
    return " ".join(s.split())


def print_table(header, rows):
    table = [header]
    for idx, q, label, m in rows:
        table.append((str(idx), q[:38], label, str(m["prompt_tok"]),
                      str(m["gen_tok"]), "%.2f" % m["ttft_ms"],
                      "%.2f" % m["decode_tok_s"], "%.2f" % m["total_ms"],
                      fmt_ppl(m["ppl"])))
    widths = [max(len(r[c]) for r in table) for c in range(len(header))]
    line = "+".join("-" * (w + 2) for w in widths)
    print(line)
    for r_i, r in enumerate(table):
        cells = [r[c].ljust(widths[c]) for c in range(len(header))]
        row = "| " + " | ".join(cells) + " |"
        # Header row is bold; the data rows stay plain so numbers read cleanly.
        print((BOLD + row + RESET) if r_i == 0 else row)
        if r_i == 0:
            print(line)
    print(line)


def chat(args):
    check_ready()
    tok = load_tokenizer()
    adapter = os.path.abspath(args.adapter)
    tag = os.path.basename(os.path.dirname(adapter)) or "adapter"
    modes = [("base", "Base"), ("parallel", "Parallel Adapter (%s)" % tag),
             ("lora", "LoRA Mock (r=32)")]
    banner("GMU SAGE interactive demo",
           [("Adapter", adapter),
            ("Matched Pad", ("%d tokens" % args.pad) if args.pad else "auto"),
            ("Rep Penalty rho", "%.4f" % args.rep_penalty),
            ("Decoding", "sampling" if args.sample else "greedy")],
           foot="Type a GMU question; blank line, q, quit, exit or Ctrl-D ends the demo.")
    while True:
        try:
            q = input("\n" + BOLD + "User:" + RESET + " ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("", "q", "quit", "exit"):
            break
        print()
        print(DIM + RULE + RESET)
        print(BOLD + "Question:" + RESET + " " + q)
        print(DIM + RULE + RESET)
        pids = tok.encode("User: %s\nAssistant:" % q)
        for mode, label in modes:
            try:
                m = run_model(mode, pids, None, gen=args.gen, max_len=args.t,
                              greedy=not args.sample, seed=args.seed,
                              adapter=adapter, pad=args.pad,
                              rep_penalty=args.rep_penalty)
            except RuntimeError as exc:
                print()
                print(badge(label))
                print("      " + YELLOW + "failed: %s" % str(exc).splitlines()[0] + RESET)
                continue
            print()
            print(badge(label))
            print(metric_line(m))
            print("      Output: %s" % (one_line(m["answer"]) or "(empty)"))
        print()
        print(DIM + RULE + RESET)
    print()
    print(BOLD + "Exiting interactive demo." + RESET)


def probe_tool(name):
    """Locate an FPGA client binary. They live in ../client-applications/."""
    for cand in (os.path.join(CLIENT_DIR, name),
                 os.path.join(BASE_DIR, name),
                 shutil.which(name) or ""):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return os.path.abspath(cand)
    return None


def run_client(path, timeout=120):
    """Run an RDMA/FFN client and return (rc, one-line summary)."""
    try:
        p = subprocess.run([path], cwd=os.path.dirname(path), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=timeout,
                           universal_newlines=True)
    except subprocess.TimeoutExpired:
        return None, "timeout after %ds" % timeout
    except OSError as exc:
        return None, "exec failed: %s" % exc.strerror
    lines = [l.strip() for l in p.stdout.splitlines() if l.strip()]
    # Perf tools print throughput lines; keep the most informative one.
    keep = [l for l in lines if re.search(r"(?i)(GB/s|MB/s|GiB|MiB/s|bandwidth|latency)", l)]
    summary = keep[-1] if keep else (lines[-1] if lines else "no output")
    return p.returncode, summary


def hw_check(args):
    """5-line FPGA readiness summary. Nothing here opens /dev/picoevb itself.

    The clients are the only things that touch the device, so they are executed
    only when the node is readable/writable for this uid; otherwise the exact
    sudo command is printed instead.
    """
    dev = "/dev/picoevb"
    exists = os.path.exists(dev)
    mode = owner = "n/a"
    writable = False
    if exists:
        st = os.stat(dev)
        mode = stat.filemode(st.st_mode)
        owner = "%d:%d" % (st.st_uid, st.st_gid)
        writable = os.access(dev, os.R_OK | os.W_OK)
    loaded = subprocess.run(["lsmod"], stdout=subprocess.PIPE,
                            universal_newlines=True).stdout
    mod = "loaded" if "picoevb_rdma" in loaded else "NOT loaded"

    print()
    banner("FPGA hardware readiness check", [],
           foot="Non-blocking: nothing here opens /dev/picoevb, loads a module or runs a DMA.")
    print("[1/5] device %s: %s %s %s access=%s" %
          (dev, "present" if exists else "ABSENT", mode, owner,
           "readwrite" if writable else "denied"))
    if not writable:
        print("      -> grant access, then re-run:  sudo chmod 666 /dev/picoevb")
        print("         (or: sudo usermod -aG $(stat -c '%G' /dev/picoevb) $USER; re-login)")
    print("[2/5] kernel driver picoevb_rdma: %s" % mod)

    for i, name in enumerate(RDMA_TOOLS, 3):
        path = probe_tool(name)
        if not path:
            print("[%d/5] %s: not found in %s" % (i, name, CLIENT_DIR))
            continue
        if not writable:
            print("[%d/5] %s: %s (not run: device root-only)" % (i, name, path))
            continue
        rc, summary = run_client(path)
        tag = "rc=0" if rc == 0 else ("rc=%s" % rc if rc is not None else "FAILED")
        print("[%d/5] %s: %s | %s" % (i, name, tag, summary))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--benchmark", action="store_true", help="run the GMU held-out table")
    g.add_argument("--chat", action="store_true", help="interactive three-way chat")
    g.add_argument("--hw-check", action="store_true", help="non-blocking hardware check")
    ap.add_argument("--prompts", type=int, default=6, help="number of held-out prompts")
    ap.add_argument("--gen", type=int, default=48, help="max new tokens")
    ap.add_argument("--t", type=int, default=1024, help="max sequence length")
    ap.add_argument("--seed", type=int, default=1337, help="sampling seed")
    ap.add_argument("--sample", action="store_true", help="sample instead of greedy in --chat")
    ap.add_argument("--adapter", default=ADAPTER,
                    help="parallel adapter .bin (default out_adapter/adapter_params_00001000.bin)")
    ap.add_argument("--pad", type=int, default=0,
                    help="force identical padded forward length across modes (e.g. 128)")
    ap.add_argument("--rep_penalty", "--rep-penalty", dest="rep_penalty", type=float,
                    default=1.0, help="repetition penalty rho (1.0 = off, 1.15 typical)")
    ap.add_argument("--no-parallel", dest="with_parallel", action="store_false",
                    help="benchmark only Base and LoRA mock")
    ap.add_argument("--csv", default=None, help="CSV output path (default demo_results.csv)")
    args = ap.parse_args()

    if args.benchmark:
        bench(args)
    elif args.chat:
        chat(args)
    else:
        hw_check(args)


if __name__ == "__main__":
    main()