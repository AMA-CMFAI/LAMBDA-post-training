"""Shared full-parameter SFT and SDFT primitives for review.

Use Python 3.11, recent PyTorch with FSDP2, Transformers with Qwen3.5,
NumPy and safetensors. Inputs are tokenized text/tool traces. This runner
does not supply image pixels. It registers every student parameter with
AdamW; parameters on an unused branch (e.g. the vision tower) get no gradient.
The base must be a local, complete HF checkpoint, with its tokenizer assets.
One optimizer update covers a whole global batch. Exported HF directories
hold policy weights for handoff, not resumable optimizer or EMA state.

The trainer emits local numeric events. To mirror them to an authenticated
private SwanLab run, separately invoke python tools/metrics.py OUTPUT_DIR
--name UNIQUE_RUN_NAME --stream train --export online --watch.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
import json
import math
import os
import shutil

import torch
from torch import nn
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from prift import ce
from tools.metrics import emit


@dataclass
class Example:
    ids: torch.Tensor
    loc: torch.Tensor
    labels: torch.Tensor
    weights: torch.Tensor
    teacher_ids: torch.Tensor | None = None
    teacher_loc: torch.Tensor | None = None

    def to(self, device):
        return Example(
            *(
                None if x is None else x.to(device)
                for x in (
                    self.ids,
                    self.loc,
                    self.labels,
                    self.weights,
                    self.teacher_ids,
                    self.teacher_loc,
                )
            )
        )


def token_kl(student_logits, teacher_logits, direction, temperature):
    """Forward = KL(teacher || student). Reverse = KL(student || teacher)."""
    if (
        direction not in ("forward", "reverse")
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("Check KL direction or temperature")
    student = (student_logits.float() / temperature).log_softmax(-1)
    teacher = (teacher_logits.detach().float() / temperature).log_softmax(-1)
    p, q = (teacher, student) if direction == "forward" else (student, teacher)
    return (p.exp() * (p - q)).sum(-1) * temperature**2


class TrainingObjective(nn.Module):
    """Project only supervised positions, recomputing small vocabulary blocks on backward."""

    def __init__(
        self, student, teacher=None, chunk=128, direction="forward", temperature=1.0
    ):
        super().__init__()
        if chunk < 1:
            raise ValueError("loss chunk size must be positive")
        self.student = student.requires_grad_(True)
        self.teacher = teacher
        if teacher is not None:
            if teacher is student:
                raise ValueError("EMA teacher must be a separate model")
            teacher.requires_grad_(False).eval()
        self.chunk, self.direction, self.temperature = chunk, direction, temperature

    @staticmethod
    def features(model, ids, loc):
        hidden = model.model(
            input_ids=ids.unsqueeze(0), use_cache=False, return_dict=True
        ).last_hidden_state
        return hidden[0].index_select(0, loc)

    def forward(self, example):
        teacher_hidden = None
        if self.teacher is not None:
            with torch.no_grad():
                teacher_hidden = self.features(
                    self.teacher, example.teacher_ids, example.teacher_loc
                )
        student_hidden = self.features(self.student, example.ids, example.loc)

        def block(hidden, labels, weights, teacher_features):
            if teacher_features is None:
                return ce(hidden, self.student.lm_head, labels, weights)
            with torch.no_grad():
                teacher_logits = self.teacher.lm_head(teacher_features)
            kl = token_kl(
                self.student.lm_head(hidden),
                teacher_logits,
                self.direction,
                self.temperature,
            )
            return (kl * weights).sum()

        loss = student_hidden.new_zeros((), dtype=torch.float32)
        for i in range(0, len(example.loc), self.chunk):
            sl = slice(i, i + self.chunk)
            target = None if teacher_hidden is None else teacher_hidden[sl]
            loss = loss + checkpoint(
                block,
                student_hidden[sl],
                example.labels[sl],
                example.weights[sl],
                target,
                use_reentrant=False,
            )
        return loss

    @torch.no_grad()
    def update_teacher(self, decay):
        if not 0 <= decay <= 1 or self.teacher is None:
            raise ValueError("Invalid EMA configuration")
        for (n, old), (m, new) in zip(
            self.teacher.named_parameters(),
            self.student.named_parameters(),
            strict=True,
        ):
            if n != m or old.shape != new.shape:
                raise RuntimeError("Teacher and student parameters differ")
            # Each pair has the same local shard placement under FSDP2.
            old.lerp_(new, 1 - decay)


def add_common(parser):
    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Local Qwen/Qwen3.5-9B or a student HF export",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New directory on shared storage"
    )
    parser.add_argument(
        "--lr", type=float, required=True, help="Peak full-parameter learning rate"
    )
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--loss-chunk",
        type=int,
        default=128,
        help="Output projection block size, no truncation",
    )
    parser.add_argument(
        "--attention", default="sdpa", choices=("sdpa", "flash_attention_2")
    )
    parser.add_argument("--seed", type=int, default=42)


class Runtime:
    """Use torchrun for multi-GPU jobs. All ranks must see the same data and output path."""

    def __init__(self, args, distill=False):
        if not (
            args.lr > 0
            and args.clip > 0
            and args.weight_decay >= 0
            and all(map(math.isfinite, (args.lr, args.clip, args.weight_decay)))
        ):
            raise ValueError("Invalid learning rate, gradient clipping or weight decay")
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Training requires CUDA. Use test_training.py for CPU checks."
            )
        if (args.model / "adapter_config.json").exists():
            raise ValueError(
                "Supply a full model checkpoint. Merge any adapters separately."
            )
        self.device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        torch.cuda.set_device(self.device)
        self.world = int(os.getenv("WORLD_SIZE", "1"))
        self.rank = int(os.getenv("RANK", "0"))
        self.args = args
        os.umask(0o077)
        if self.world > 1:
            dist.init_process_group("nccl", timeout=timedelta(hours=3))
            self.control = dist.new_group(backend="gloo", timeout=timedelta(hours=24))
        if self.rank == 0:
            args.output.mkdir(parents=True, exist_ok=False)
        self.barrier()
        torch.manual_seed(args.seed)
        from transformers import AutoModelForImageTextToText

        def load():
            model = AutoModelForImageTextToText.from_pretrained(
                args.model,
                local_files_only=True,
                dtype=torch.float32,
                attn_implementation=args.attention,
            )
            return model

        student = load().train()
        student.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        teacher = load() if distill else None
        self.net = TrainingObjective(
            student,
            teacher,
            args.loss_chunk,
            getattr(args, "direction", "forward"),
            getattr(args, "temperature", 1.0),
        )
        if self.world > 1:
            from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

            policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.float32
            )
            for model in (student, teacher):
                if model is not None:
                    for layer in model.model.language_model.layers:
                        fully_shard(layer, mp_policy=policy)
            fully_shard(self.net, mp_policy=policy)
        else:
            self.net.to(self.device)
        self.optimizer = torch.optim.AdamW(
            student.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            foreach=False,
        )
        self.log(
            dict(
                event="init",
                world=self.world,
                student_parameters=sum(p.numel() for p in student.parameters()),
                teacher="ema" if distill else None,
                peak_lr=args.lr,
            )
        )

    def log(self, record):
        if self.rank == 0:
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            with (self.args.output / "metrics.jsonl").open("a") as f:
                print(line, file=f)
            if "loss" in record:
                metrics = dict(
                    loss=record["loss"],
                    labels=record["supervised_tokens"],
                    lr=record["lr"],
                    grad_norm=record["grad_norm"],
                    cuda_gb=record["peak_gib"],
                    optimizer_step=record["step"],
                )
                if "direction" in record:
                    metrics["kl"] = record["loss"]
                if "epoch_fraction" in record:
                    metrics["epoch"] = record["epoch_fraction"]
                emit(self.args.output, "train", record["step"], metrics)

    def barrier(self):
        if self.world > 1:
            dist.barrier(group=self.control)

    def reduce(self, x, op=dist.ReduceOp.SUM):
        if self.world > 1:
            dist.all_reduce(x, op=op)
        return x

    def step(self, examples, lr, step, **fields):
        """Weights already define a global sum. FSDP averages gradients across ranks."""
        rounds = int(
            self.reduce(
                torch.tensor(len(examples), device=self.device), dist.ReduceOp.MAX
            ).item()
        )
        if not rounds:
            raise ValueError("Cannot update on an empty global batch")
        self.optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=self.device)
        for i in range(rounds):
            if i < len(examples):
                ex = examples[i].to(self.device)
            else:
                # All ranks enter exactly the same number of FSDP collectives.
                ex = dummy_example(self.net.teacher is not None).to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = self.net(ex)
            total += loss.detach()
            (loss * self.world).backward()
        total = self.reduce(total)
        if not torch.isfinite(total):
            raise FloatingPointError("Non-finite global objective, update cancelled")
        norm = nn.utils.clip_grad_norm_(
            self.net.student.parameters(),
            self.args.clip,
            error_if_nonfinite=True,
            foreach=False,
        )
        if hasattr(norm, "full_tensor"):
            norm = norm.full_tensor()
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.net.teacher is not None:
            self.net.update_teacher(self.args.ema)
        self.log(
            dict(
                step=step,
                loss=total.item(),
                lr=lr,
                grad_norm=norm.item(),
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                **fields,
            )
        )

    def export(self, step):
        """Atomically publish a student-only HF checkpoint; all ranks must participate."""
        where = self.args.output / f"step-{step:06d}"
        if self.world > 1:
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                get_model_state_dict,
            )

            state = get_model_state_dict(
                self.net.student,
                options=StateDictOptions(full_state_dict=True, cpu_offload=True),
            )
        else:
            state = self.net.student.state_dict()
        if self.rank == 0:
            stage = where.with_suffix(".partial")
            stage.mkdir(exist_ok=False)
            state = {
                k: (
                    v.detach().cpu().to(torch.bfloat16)
                    if v.is_floating_point()
                    else v.cpu()
                )
                for k, v in state.items()
            }
            self.net.student.save_pretrained(
                stage, state_dict=state, max_shard_size="4GB"
            )
            for pattern in (
                "tokenizer*",
                "vocab.json",
                "merges.txt",
                "*.jinja",
                "*processor_config.json",
                "special_tokens_map.json",
                "added_tokens.json",
            ):
                for src in self.args.model.glob(pattern):
                    if src.is_file() and src.suffix in (
                        ".txt",
                        ".json",
                        ".jinja",
                        ".model",
                    ):
                        shutil.copyfile(src, stage / src.name)
            stage.rename(where)
            self.log(dict(event="export", step=step))
        self.barrier()
        return where

    def close(self):
        if self.world > 1:
            dist.destroy_process_group()


def dummy_example(distill):
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    loc = torch.tensor([2], dtype=torch.long)
    return Example(
        ids,
        loc,
        ids[-1:],
        torch.zeros(1),
        ids if distill else None,
        loc if distill else None,
    )
