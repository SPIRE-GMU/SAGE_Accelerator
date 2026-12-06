import os, sys
import numpy as np
import tiktoken
from concurrent.futures import ProcessPoolExecutor

SEED = 1234          # fixed so the train/val split is reproducible across reruns
EOT = 50256          # gpt2 "end of text" id; encode_ordinary never emits it, so it is a safe separator


def encode_range(args):
    """Encode one byte range and return a list of per-document uint16 arrays."""
    src, start, end = args
    with open(src, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start)
    text = chunk.decode("utf-8", errors="replace")

    enc = tiktoken.get_encoding("gpt2")
    docs = []
    for s in text.split("\n\n"):
        if not s.strip():
            continue
        ids = enc.encode_ordinary(s)
        ids.append(EOT)
        docs.append(np.asarray(ids, dtype=np.uint16))
    return docs


def split_points(src, n):
    """Byte ranges, each boundary slid forward to the next blank line."""
    size = os.path.getsize(src)
    step = size // n
    bounds = []
    pos = 0
    with open(src, "rb") as f:
        for i in range(n):
            end = size if i == n - 1 else (i + 1) * step
            if i > 0:
                f.seek(end)
                idx = f.read(65536).find(b"\n\n")
                if idx >= 0:
                    end += idx + 2
            if end > pos:
                bounds.append((pos, end))
                pos = end
    return bounds


def main():
    if len(sys.argv) < 2:
        print("usage: python txt2bin_par.py <input.txt> [output_dir] [workers]")
        sys.exit(1)

    src = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    os.makedirs(out_dir, exist_ok=True)

    bounds = split_points(src, workers * 4)
    print(f"{os.path.getsize(src):,} bytes -> {len(bounds)} chunks across {workers} workers")

    docs = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        ranges = [(src, a, b) for a, b in bounds]
        for i, part in enumerate(ex.map(encode_range, ranges, chunksize=1)):
            docs.extend(part)
            print(f"  chunk {i + 1}/{len(bounds)}: {sum(d.size for d in docs):,} tokens "
                  f"in {len(docs):,} docs", flush=True)

    if not docs:
        print("ERROR: produced zero documents - check that the file is plain text")
        sys.exit(1)

    # shuffle whole documents, never individual tokens: llm.c reads contiguous
    # B*T windows as training examples, so a token-level shuffle would feed it noise
    order = np.random.default_rng(SEED).permutation(len(docs))
    toks = np.concatenate([docs[j] for j in order])
    n = int(toks.size)

    def write(name, t):
        h = np.zeros(256, dtype=np.int32)
        h[0], h[1], h[2] = 20240520, 1, t.size
        p = os.path.join(out_dir, name)
        with open(p, "wb") as f:
            f.write(h.tobytes())
            f.write(t.astype("<u2", copy=False).tobytes())
        print(f"{name}: {t.size:,} tokens, {os.path.getsize(p):,} bytes")

    n_val = min(200000, n // 10)
    print(f"shuffled {len(docs):,} docs with seed {SEED}; {n:,} tokens total")
    write("gmu_val.bin", toks[:n_val])
    write("gmu_train.bin", toks[n_val:])


if __name__ == "__main__":          # required on Windows
    main()
