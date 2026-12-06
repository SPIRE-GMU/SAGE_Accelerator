"""LoRA instruction tuning for GPT-2.

LoRA: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models",
arXiv:2106.09685. The paper's GPT-2 configuration is r=8..64, alpha=16..32,
dropout 0.05, lr 3e-4, batch 32, applied to attention projections only.

Loss is masked over the prompt so the model is only trained to produce the
response - the standard SFT objective from InstructGPT (Ouyang et al.,
arXiv:2203.02155, section 3).
"""
import argparse, json, os, sys
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)
from peft import LoraConfig, TaskType, get_peft_model

RESPONSE_MARKER = "### Response:\n"


class Collator:
    """Pad input_ids with the pad token and labels with -100.

    Deliberately not DataCollatorForLanguageModeling: that class has varied in
    whether it honours caller-supplied labels, and silently losing our mask
    would train on the prompt and go unnoticed.
    """

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, feats):
        width = max(len(f["input_ids"]) for f in feats)

        def pad(seq, value):
            return list(seq) + [value] * (width - len(seq))

        return {
            "input_ids": torch.tensor([pad(f["input_ids"], self.pad_id) for f in feats]),
            "attention_mask": torch.tensor([pad(f["attention_mask"], 0) for f in feats]),
            "labels": torch.tensor([pad(f["labels"], -100) for f in feats]),
        }



class InstructionDataset(Dataset):
    def __init__(self, path, tokenizer, max_len):
        self.rows = [json.loads(l)["text"] for l in open(path, encoding="utf-8")]
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        text = self.rows[i]
        enc = self.tok(text, truncation=True, max_length=self.max_len,
                       padding=False, add_special_tokens=False)
        ids = enc["input_ids"]

        # mask everything up to and including "### Response:\n"
        prompt = text.split(RESPONSE_MARKER)[0] + RESPONSE_MARKER
        plen = len(self.tok(prompt, add_special_tokens=False)["input_ids"])
        plen = min(plen, len(ids) - 1)          # always train on >= 1 token
        labels = [-100] * plen + ids[plen:]

        return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="./gmu_gpt2_hf",
                   help="HF model dir (output of export_hf.py) or 'gpt2'")
    p.add_argument("--train", default="data/train.jsonl")
    p.add_argument("--val", default="data/val.jsonl")
    p.add_argument("--out", default="./lora")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--batch", type=int, default=4, help="per device")
    p.add_argument("--accum", type=int, default=8, help="effective batch = batch*accum")
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--steps", type=int, default=-1, help="max_steps, -1 = full epochs")
    a = p.parse_args()

    if not os.path.exists(a.train):
        print(f"missing {a.train} - run build_dataset.py first")
        sys.exit(1)

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"                  # correct for causal LM training

    # Volta (Jetson AGX Xavier) has no bf16 unit; fp16 is the half-precision path there
    use_fp16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8

    mdl = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.float16 if use_fp16 else torch.float32,
        attn_implementation="eager")             # flash-attn unavailable on this board
    mdl.config.use_cache = False

    cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05,
        target_modules=["c_attn", "c_proj"],     # attention only, per the LoRA paper
        bias="none",
    )
    mdl = get_peft_model(mdl, cfg)
    mdl.print_trainable_parameters()            # expect ~0.5M of 124M at r=16

    train_ds = InstructionDataset(a.train, tok, a.max_len)
    val_ds = InstructionDataset(a.val, tok, a.max_len) if os.path.exists(a.val) else None

    common = dict(
        output_dir=a.out,
        per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.accum,
        learning_rate=a.lr,
        num_train_epochs=a.epochs,
        max_steps=a.steps,
        warmup_ratio=0.03,
        weight_decay=0.0,                       # LoRA paper uses 0 for GPT-2
        lr_scheduler_type="constant_with_warmup",
        fp16=use_fp16,
        logging_steps=10,
        save_strategy="steps",
        save_steps=max(50, a.steps // 4 if a.steps > 0 else 500),
        report_to="none",
        dataloader_num_workers=0,
    )

    # transformers renamed evaluation_strategy -> eval_strategy; try the new name first
    try:
        args = TrainingArguments(eval_strategy="steps" if val_ds else "no",
                                 eval_steps=100 if val_ds else None, **common)
    except TypeError:
        args = TrainingArguments(evaluation_strategy="steps" if val_ds else "no",
                                 eval_steps=100 if val_ds else None, **common)

    tr = Trainer(model=mdl, args=args, train_dataset=train_ds,
                 eval_dataset=val_ds, data_collator=Collator(tok.pad_token_id))
    tr.train()

    mdl.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print(f"\nadapter written to {a.out}")


if __name__ == "__main__":
    main()
