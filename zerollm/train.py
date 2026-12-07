"""Training loop for ZeroLM — plain PyTorch, no Trainer, no HF."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict

import torch
import torch.nn.functional as F

from .data import TokenDataset
from .model import ModelConfig, ZeroLM, load_checkpoint
from .tokenizer import BPETokenizer


def lr_at(step: int, total: int, lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    if step >= total:
        return min_lr
    ratio = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * ratio))


def save(model: ZeroLM, optimizer, step: int, out_dir: str, best_val: float | None, name="ckpt.pt"):
    path = os.path.join(out_dir, name)
    torch.save({
        "config": asdict(model.config),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_val": best_val,
    }, path)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description="Train ZeroLM from scratch")
    p.add_argument("--train-bin", required=True)
    p.add_argument("--val-bin", default=None)
    p.add_argument("--tokenizer", required=True, help="tokenizer.json produced by prepare")
    p.add_argument("--out-dir", default="runs/tinystories")
    p.add_argument("--resume", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--sample-interval", type=int, default=0)
    p.add_argument("--sample-prompt", default="In the beginning God created")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-layer", type=int, default=8)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=1376)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--compile", action="store_true")
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = BPETokenizer.load(args.tokenizer)
    val_set = TokenDataset(args.val_bin, args.block_size, args.device) if args.val_bin else None
    train_set = TokenDataset(args.train_bin, args.block_size, args.device)

    start_step = 0
    if args.resume:
        model, ckpt = load_checkpoint(args.resume, map_location=args.device)
        model.to(args.device)
        cfg = model.config
        start_step = int(ckpt.get("step", 0))
        best_val = ckpt.get("best_val")
        print(f"resumed {args.resume} at step {start_step}", flush=True)
    else:
        cfg = ModelConfig(
            vocab_size=len(tokenizer),
            d_model=args.d_model, n_layer=args.n_layer,
            n_head=args.n_head, d_ff=args.d_ff,
            max_seq_len=args.block_size, dropout=args.dropout,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        model = ZeroLM(cfg).to(args.device)
        best_val = None

    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() < 2 or "wte" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
    )
    if args.resume and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
        for g in optimizer.param_groups:
            g["lr"] = args.lr

    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    amp_dtype = dtype_map[args.dtype]
    use_amp = args.dtype != "fp32" and args.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=args.dtype == "fp16")


    @torch.no_grad()
    def evaluate():
        if val_set is None:
            return None
        model.eval()
        total, count = 0.0, 0
        gen = torch.Generator().manual_seed(1234)
        for _ in range(args.eval_batches):
            x, y = val_set.get_batch(args.batch_size, generator=gen)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                loss = model(x, labels=y).loss
            total += loss.item()
            count += 1
        model.train()
        return total / max(1, count)

    log_path = os.path.join(args.out_dir, "train.jsonl")
    model.train()
    tokens_per_step = args.batch_size * args.block_size * args.grad_accum
    print(f"params: {model.num_parameters():,} total | "
          f"{model.num_parameters(non_embedding=True):,} non-embedding | "
          f"{tokens_per_step:,} tokens/step", flush=True)
    t0 = time.time()
    running = None
    optimizer.zero_grad(set_to_none=True)

    for step in range(start_step, args.steps):
        lr = lr_at(step, args.steps, args.lr, args.min_lr, args.warmup)
        for g in optimizer.param_groups:
            g["lr"] = lr

        step_loss = 0.0
        for micro in range(args.grad_accum):
            x, y = train_set.get_batch(args.batch_size)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                loss = model(x, labels=y).loss / args.grad_accum
            scaler.scale(loss).backward()
            step_loss += loss.item()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        running = step_loss if running is None else 0.9 * running + 0.1 * step_loss

        if (step + 1) % args.log_interval == 0:
            elapsed = time.time() - t0
            done = step + 1 - start_step
            tps = done * tokens_per_step / max(elapsed, 1e-6)
            msg = {"step": step + 1, "loss": round(step_loss, 4),
                   "loss_ema": round(running, 4), "lr": f"{lr:.2e}",
                   "tok_s": int(tps), "elapsed_s": int(elapsed)}
            print(json.dumps(msg), flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(msg) + "\n")

        if (step + 1) % args.save_interval == 0 or step + 1 == args.steps:
            path = save(model, optimizer, step + 1, args.out_dir, best_val)
            print(f"saved {path}", flush=True)

        if args.eval_interval and (step + 1) % args.eval_interval == 0:
            val = evaluate()
            if val is not None:
                msg = {"step": step + 1, "val_loss": round(val, 4),
                       "ppl": round(math.exp(val), 2)}
                print(json.dumps(msg), flush=True)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(msg) + "\n")
                if best_val is None or val < best_val:
                    best_val = val
                    save(model, optimizer, step + 1, args.out_dir, best_val, name="best.pt")

        if args.sample_interval and (step + 1) % args.sample_interval == 0:
            model.eval()
            ids = torch.tensor([tokenizer.encode(args.sample_prompt)], device=args.device)
            out = model.generate(ids, max_new_tokens=120, temperature=0.8, top_p=0.9)
            print("--- sample ---\n" + tokenizer.decode(out[0]) + "\n--------------", flush=True)
            model.train()

    print("training done", flush=True)


if __name__ == "__main__":
    main()
