# GMU GPT-2 instruction tuning (LoRA)

Chat harness + LoRA instruction tuning for the local GPT-2 checkpoint, built
entirely on published methods rather than new design.

## Files

| File | Purpose |
|---|---|
| `requirements.txt` | Python deps |
| `build_dataset.py` | Alpaca 52k + templated GMU examples -> `data/{train,val}.jsonl` |
| `train_lora.py` | LoRA supervised fine-tuning with prompt-masked loss |
| `chat.py` | interactive multi-turn chat with per-turn metrics |
| `evaluate.py` | response perplexity, prefill ms, decode tok/s, peak memory |
| `bench.py` | latency/throughput sweep over batch and prompt length -> `bench.csv` |
| `bitflip.py` | single-bit-flip injection, base vs adapter -> `bitflip.csv` |

## Method -> paper mapping

| Choice | Source |
|---|---|
| Low-rank adapters on `c_attn`/`c_proj`, r=16, alpha=32, dropout 0.05 | Hu et al., *LoRA*, arXiv:2106.09685 (GPT-2 config, Tables 5/9) |
| Instruction prompt template | Taori et al., *Stanford Alpaca*, 2023 |
| 52k instruction corpus | `vicgalle/alpaca-gpt4` (Alpaca-format restatement of the above) |
| Templated domain examples from raw passages | Wang et al., *Self-Instruct*, arXiv:2212.10560 |
| Masking loss over the prompt, training only the completion | Ouyang et al., *InstructGPT*, arXiv:2203.02155, sec. 3 |
| Small high-quality domain set is sufficient | Zhou et al., *LIMA*, arXiv:2305.11206 |
| 1024-token context limit, history trimming | Radford et al., *Language Models are Unsupervised Multitask Learners*, 2019 |
| Adapter-vs-LoRA comparison baseline | Houlsby et al., arXiv:1902.00751 (the bottleneck adapter `llmc-gpt2` implements) |
| Bit-flip injection into GPU-resident weights | Hochstrasser et al., *Closing the Gap: ... Resilience Limit of DNNs in GPU cores*, DSN 2022 |
| Soft-error injection into LLM weight memory | Kuenzer et al., arXiv:2305.11290 |
| Sign / exponent / mantissa asymmetry in weight bit flips | Herdt et al., *Comprehensive and Precise Online DNN Error Analysis*, DSN 2019 |
| Latency + throughput metric set (TTFT, prefill/decode split, tokens/s) | PaLM inference benchmarking convention; see Kwon et al., *PagedAttention*, arXiv:2309.06180 |

**Not from any paper:** the base-vs-LoRA bit-flip comparison itself. The
injection methodology is standard; nobody has published a recipe for
"which is more bit-sensitive, frozen weights or a low-rank adapter." That is
your contribution, which is why `bitflip.py` reports both per-flip and
per-megabit-normalised failure rates — the two sets differ by ~200x in size and
a raw count would be meaningless.

## Run order

```bash
pip install -r requirements.txt

# 1. export the STOCK checkpoint - no GMU retraining needed for any of this
#    (run from the llmc-gpt2 directory; -s False avoids flash-attention)
python dev/eval/export_hf.py -i gpt2_124M.bin \
       -o /path/to/gmu-instruct/gmu_gpt2_hf -d float32 -s False
#    gpt2_124M.bin (fp32, header version 3) is preferred; gpt2_124M_bf16.bin
#    (version 5) also works - export_hf.py accepts both. Later, swap in your
#    properly-trained GMU base by changing only this one line.

# 2. build the instruction set
python build_dataset.py /path/to/text-content-extended.txt

# 3. train the LoRA adapter
python train_lora.py --model ./gmu_gpt2_hf --out ./lora \
       --epochs 3 --lr 2e-4 --rank 16 --batch 4 --accum 8

# 4. latency + throughput sweep
python bench.py --base ./gmu_gpt2_hf                  --csv bench_base.csv
python bench.py --base ./gmu_gpt2_hf --adapter ./lora --csv bench_lora.csv

# 5. quality + speed summary
python evaluate.py --base ./gmu_gpt2_hf --adapter ./lora --val data/val.jsonl

# 6. bit-flip sensitivity
python bitflip.py --base ./gmu_gpt2_hf --target base    --trials 200 --csv bf_base.csv
python bitflip.py --base ./gmu_gpt2_hf --adapter ./lora --target all \
                  --trials 200 --csv bf_all.csv
python bitflip.py --base ./gmu_gpt2_hf --adapter ./lora --target adapter \
                  --trials 200 --csv bf_adapter.csv

# 7. chat
python chat.py --base ./gmu_gpt2_hf --adapter ./lora
python chat.py --base ./gmu_gpt2_hf                      # baseline, no adapter
```

## What each measurement answers

| Question | Tool | Columns |
|---|---|---|
| How long to the first token? | `bench.py` | `ttft_ms`, `prefill_ms` |
| How fast does it stream after? | `bench.py` | `decode_tps`, `tok_p50_ms`, `tok_p95_ms` |
| How does that scale with batch and context? | `bench.py` | sweep over `batch` x `prompt_tok` |
| Memory footprint | `bench.py`, `evaluate.py` | `peak_mem_mb` |
| Did tuning help? | `evaluate.py` | `response_ppl`, base vs base+adapter |
| How many flips break it? | `bitflip.py` | `catastrophic` rate per group |
| Which bits matter? | `bitflip.py` | `bit_class` = sign / exponent / mantissa |
| Is the adapter more fragile? | `bitflip.py` | compare `base` vs `adapter` rows |

## Hardware notes

- **Jetson AGX Xavier is Volta (sm_72).** No bf16 unit, so every script uses
  `fp16` when `device_capability < 8`. Do not switch these to bf16.
- `attn_implementation="eager"` everywhere - flash-attention-2 is unavailable here.
- Export with `-d float32`. The bf16 path in `export_hf.py` reads raw `int16`
  and reinterprets it; float32 avoids a lossy round trip on a 124M model.
- LoRA at r=16 on GPT-2 124M trains about 0.5M parameters. It fits comfortably
  in 16 GB unified memory.

## What to expect, honestly

GPT-2 124M was never instruction-tuned and has no alignment training. After this
pipeline you should see:

- **response perplexity drop** - this is your real, defensible result
- correct `### Instruction / Response` formatting behaviour
- more GMU vocabulary in completions

You should **not** expect reliable factual question answering. The model has no
retrieval and too little capacity for instruction following at this scale. If
you need correct answers about GMU, the missing piece is retrieval over your
scraped corpus, not more training.

## Known limitation in the data builder

`build_dataset.py` derives GMU examples from a fixed template over scraped
passages, so every GMU instruction is identical ("Summarize the following
passage..."). That teaches summarisation, not question answering. Generating
diverse instruction pairs would need a teacher model - the actual Self-Instruct
procedure. Documented here so the limitation is yours, not a surprise later.
