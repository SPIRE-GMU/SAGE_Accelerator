import os, sys
import numpy as np, tiktoken

src = sys.argv[1]
out_dir = os.path.join(os.path.dirname(__file__), "gmudata")
os.makedirs(out_dir, exist_ok = True)
enc = tiktoken.get_encoding("gpt2")
eot = enc._special_tokens["<|endoftext|>"]
text = open(src, encoding = "utf-8", errors = "replace").read()
toks = []
for i, s in enumerate(text.split("\n\n")):
    toks.append(eot)
    toks.extend(enc.encode_ordinary(s + ("\n\n" if i < len(text.split("\n\n")) -1 else "")))

def write(name, t):
    header = np.zeros(256, dtype = np.int32)
    header[0] = 20240520 # magic
    header[1] = 1 # version
    header[2] = len(t) # token count
    with open(os.path.join(out_dir, name), "wb") as f:
        f.write(header.tobytes())
        f.write(np.array(t, dtype = np.uint16).tobytes())
    print(f"{name}: {len(t):,} tokens, {os.path.getsize(os.path.join(out_dir, name)):,} bytes")
n_val = min(32768, len(toks) // 10)
write("gmu_val.bin", toks[:n_val])
write("gmu_train.bin", toks[n_val:])
