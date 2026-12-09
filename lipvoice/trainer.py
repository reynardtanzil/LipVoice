"""Loop training & evaluasi CTC (dipakai train.py, personalize.py, evaluate.py)."""
from __future__ import annotations

import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import LipDataset, collate
from .decoding import greedy_decode
from .metrics import ErrorAccumulator
from .text import CharTokenizer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(rows, cfg, tok, train: bool, batch_size: int | None = None) -> DataLoader:
    D = cfg["data"]
    ds = LipDataset(rows, cfg["paths"]["processed_dir"], tok, train, D["crop"],
                    D.get("augment"), D["min_valid"], D["max_frames"])
    return DataLoader(ds, batch_size=batch_size or cfg["train"]["batch_size"], shuffle=train,
                      num_workers=cfg["train"]["num_workers"], collate_fn=collate,
                      drop_last=train and len(ds) > (batch_size or cfg["train"]["batch_size"]),
                      pin_memory=torch.cuda.is_available(), persistent_workers=False)


def cosine_warmup(optimizer, warmup_steps: int, total_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def run_epoch(model, loader, optimizer, scheduler, scaler, device, grad_clip, amp: bool):
    model.train()
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    tot, n = 0.0, 0
    for b in loader:
        video, lm = b["video"].to(device, non_blocking=True), b["lm"].to(device, non_blocking=True)
        lengths = b["lengths"].to(device)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            log_probs = model(video, lm, lengths)
        loss = ctc(log_probs.float().transpose(0, 1), b["targets"], lengths.cpu(), b["target_lengths"])
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        tot += loss.item() * len(b["texts"])
        n += len(b["texts"])
    return tot / max(1, n)


@torch.no_grad()
def evaluate(model, loader, tok: CharTokenizer, device, decode_fn=None, max_print: int = 5):
    """decode_fn(log_probs_np) -> teks. Default: greedy."""
    model.eval()
    acc, per_spk, samples = ErrorAccumulator(), {}, []
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    loss_tot, n = 0.0, 0
    for b in loader:
        lengths = b["lengths"].to(device)
        lp = model(b["video"].to(device), b["lm"].to(device), lengths)
        loss_tot += ctc(lp.float().transpose(0, 1), b["targets"], lengths.cpu(),
                        b["target_lengths"]).item() * len(b["texts"])
        n += len(b["texts"])
        lp = lp.cpu().numpy()
        for i, ref in enumerate(b["texts"]):
            x = lp[i, : int(b["lengths"][i])]
            hyp = decode_fn(x) if decode_fn else greedy_decode(x, tok)[0]
            acc.add(ref, hyp)
            per_spk.setdefault(b["speakers"][i], ErrorAccumulator()).add(ref, hyp)
            if len(samples) < max_print:
                samples.append((ref, hyp))
    res = acc.summary()
    res["loss"] = loss_tot / max(1, n)
    res["per_speaker"] = {k: v.summary() for k, v in per_spk.items()}
    res["samples"] = samples
    return res


def save_checkpoint(path, model, cfg, tok, epoch, metrics, optimizer=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg, "chars": tok.chars, "epoch": epoch,
                "metrics": {k: v for k, v in metrics.items() if k not in ("samples", "per_speaker")},
                "optimizer": optimizer.state_dict() if optimizer else None}, path)


def fit(model, cfg, tok, train_rows, val_rows, out_dir, device, log_name="train_log.jsonl",
        frozen_prefixes: tuple[str, ...] = ()):
    T = cfg["train"]
    train_dl = make_loader(train_rows, cfg, tok, True)
    val_dl = make_loader(val_rows, cfg, tok, False) if val_rows else None
    if len(train_dl.dataset) == 0:
        raise SystemExit("Data training kosong. Cek manifest / split / min_valid.")
    print(f"train={len(train_dl.dataset)} val={len(val_dl.dataset) if val_dl else 0}")

    def set_frozen(freeze: bool):
        for name, p in model.named_parameters():
            if any(name.startswith(f) for f in frozen_prefixes):
                p.requires_grad = not freeze

    params = [p for p in model.parameters()]
    opt = torch.optim.AdamW(params, lr=T["lr"], weight_decay=T["weight_decay"])
    steps = max(1, len(train_dl)) * T["epochs"]
    sched = cosine_warmup(opt, max(1, len(train_dl)) * T["warmup_epochs"], steps)
    scaler = torch.amp.GradScaler(device.type, enabled=T["amp"] and device.type == "cuda")

    best, bad = float("inf"), 0
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, log_name)
    for ep in range(1, T["epochs"] + 1):
        set_frozen(ep <= T.get("freeze_frontend_epochs", 0))
        t0 = time.time()
        tr_loss = run_epoch(model, train_dl, opt, sched, scaler, device, T["grad_clip"], T["amp"])
        res = evaluate(model, val_dl, tok, device) if val_dl and len(val_dl.dataset) else \
            evaluate(model, make_loader(train_rows[:64], cfg, tok, False), tok, device)
        line = {"epoch": ep, "train_loss": round(tr_loss, 4), "val_loss": round(res["loss"], 4),
                "wer": round(res["wer"], 4), "cer": round(res["cer"], 4),
                "sent_acc": round(res["sent_acc"], 4), "lr": opt.param_groups[0]["lr"],
                "sec": round(time.time() - t0, 1)}
        print(json.dumps(line))
        for ref, hyp in res["samples"][:3]:
            print(f"   REF: {ref}\n   HYP: {hyp}")
        with open(log_path, "a") as f:
            f.write(json.dumps(line) + "\n")
        save_checkpoint(os.path.join(out_dir, "last.pt"), model, cfg, tok, ep, res, opt)
        score = res["wer"] + 0.5 * res["cer"]
        if score < best:
            best, bad = score, 0
            save_checkpoint(os.path.join(out_dir, "best.pt"), model, cfg, tok, ep, res)
            print(f"   * best baru (WER {res['wer']:.3f}, CER {res['cer']:.3f})")
        else:
            bad += 1
            if bad >= T["patience"]:
                print("Early stopping.")
                break
    return os.path.join(out_dir, "best.pt")
