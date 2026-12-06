#!/usr/bin/env python3
"""Convert a chat-format JSONL into llm.c's uint16 bin format.

Usage:
    python jsonl2bin.py <input.jsonl> [output_dir] [--system once|per-record|drop]

One training document per JSONL record: the messages joined as role-prefixed
lines, terminated by EOT.

Exact duplicate records are dropped. Records that ask the same question are
kept, but they are assigned to a split as a group, so a question can never
appear in both the train and the validation set. The validation split is ~10%
of the tokens, taken in whole documents.

--system controls what happens to the system prompt:
    once        emit the unique system prompt(s) once, on the train side (default)
    per-record  keep a copy in every transcript, as found in the source
    drop        remove it
"""
import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np
import tiktoken

SEED = 1234
EOT = 50256
VAL_FRACTION = 0.10


def messages(rec):
    msgs = rec.get("Messages")
    if msgs is None:
        msgs = rec.get("messages") or []
    return msgs


def transcript(rec, system_mode):
    lines = []
    for m in messages(rec):
        role = (m.get("role") or "user").strip()
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "system" and system_mode != "per-record":
            continue
        lines.append("%s: %s" % (role.capitalize(), content))
    return "\n".join(lines)


def norm(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def question_key(rec):
    for m in messages(rec):
        if (m.get("role") or "") == "user":
            return norm(m.get("content"))
    return ""


def answer_key(rec):
    return norm("\n".join((m.get("content") or "") for m in messages(rec)
                          if (m.get("role") or "") == "assistant"))


def write_bin(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0] = 20240520
    header[1] = 1
    header[2] = toks.size
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(toks.astype("<u2", copy=False).tobytes())
    h = np.fromfile(path, dtype=np.int32, count=256)
    t = np.fromfile(path, dtype=np.uint16, offset=1024)
    assert h[0] == 20240520 and h[1] == 1, path
    assert int(h[2]) == t.size == toks.size, path
    assert os.path.getsize(path) == 1024 + 2 * t.size, path
    assert int(t.max()) < 50257, path
    print("%s: %s tokens, %s bytes, sha256 %s" % (
        path, format(t.size, ","), format(os.path.getsize(path), ","),
        hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out_dir", nargs="?",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "gmuinstr"))
    ap.add_argument("--system", choices=["once", "per-record", "drop"], default="once")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    assert enc._special_tokens["<|endoftext|>"] == EOT

    seen = set()
    system_texts = []
    qkeys, akeys, arrs = [], [], []
    n_rec = n_dup = n_empty = 0
    for line in open(args.src, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        n_rec += 1
        rec = json.loads(line)
        key = hashlib.sha256(
            json.dumps(rec, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)

        for m in messages(rec):
            if (m.get("role") or "") == "system":
                t = (m.get("content") or "").strip()
                if t and t not in system_texts:
                    system_texts.append(t)

        text = transcript(rec, args.system)
        if not text:
            n_empty += 1
            continue
        ids = enc.encode_ordinary(text)
        ids.append(EOT)
        qkeys.append(question_key(rec))
        akeys.append(answer_key(rec))
        arrs.append(np.asarray(ids, dtype=np.uint16))

    if not arrs:
        print("ERROR: produced zero documents")
        sys.exit(1)

    groups = {}
    for i, qk in enumerate(qkeys):
        groups.setdefault(qk, []).append(i)
    n_conflict = sum(1 for idx in groups.values()
                     if len({akeys[i] for i in idx}) > 1)

    # group-level split: a question and all of its answers stay on one side
    rng = np.random.default_rng(SEED)
    gkeys = sorted(groups)
    order = [gkeys[j] for j in rng.permutation(len(gkeys))]
    total = sum(a.size for a in arrs)
    target = int(total * VAL_FRACTION)
    val_idx, val_tok = [], 0
    for gk in order:
        if val_tok >= target:
            break
        val_idx.extend(groups[gk])
        val_tok += sum(arrs[i].size for i in groups[gk])
    val_set = set(val_idx)
    train_idx = [i for i in range(len(arrs)) if i not in val_set]

    sys_docs = []
    if args.system == "once":
        for t in system_texts:
            ids = enc.encode_ordinary("System: " + t)
            ids.append(EOT)
            sys_docs.append(np.asarray(ids, dtype=np.uint16))

    def cat(indices, prefix):
        parts = list(prefix) + [arrs[i] for i in indices]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint16)

    train_t = cat(train_idx, sys_docs)
    val_t = cat(val_idx, [])

    print("read %d records: %d duplicate, %d empty, %d documents kept"
          % (n_rec, n_dup, n_empty, len(arrs)))
    print("unique questions: %d | questions with conflicting answers: %d"
          % (len(groups), n_conflict))
    print("system prompts: %d unique, mode=%s" % (len(system_texts), args.system))
    print("shuffled with seed %d; %s tokens total, %s train / %s val"
          % (SEED, format(int(train_t.size + val_t.size), ","),
             format(int(train_t.size), ","), format(int(val_t.size), ",")))
    write_bin(os.path.join(args.out_dir, "gmu_val.bin"), val_t)
    write_bin(os.path.join(args.out_dir, "gmu_train.bin"), train_t)
    print("train_num_batches at -b 1 -t 1024: %d" % (int(train_t.size) // 1024))


if __name__ == "__main__":
    main()
