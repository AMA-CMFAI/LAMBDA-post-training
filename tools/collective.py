"""torchrun launcher for a short allreduce and recovery check. Requires no user dataset."""

import os, json, time, datetime, socket, tempfile
from pathlib import Path
import torch
from torch import distributed as dist

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
local = int(os.environ["LOCAL_RANK"])
use_gpu = os.getenv("SMOKE_CPU") != "1"
assert world > 1
if use_gpu:
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
else:
    dev = torch.device("cpu")
    torch.set_num_threads(1)
dist.init_process_group(
    backend="nccl" if use_gpu else "gloo", timeout=datetime.timedelta(seconds=180)
)


def sync():
    if use_gpu:
        torch.cuda.synchronize()


try:
    topology = [None] * world
    dist.all_gather_object(
        topology,
        (
            socket.gethostname(),
            local,
            str(torch.cuda.get_device_name(local)) if use_gpu else "cpu",
        ),
    )
    assert len(set((n, i) for n, i, _ in topology)) == world
    if not rank:
        print(json.dumps(dict(world=world, devices=topology)), flush=True)
    # Numbers below are collective algorithm throughput, not independent point-to-point measurements.
    for mb in (1, 32, 128, 512) if use_gpu else (1,):
        t = torch.ones(mb * 1024**2 // 4, dtype=torch.float32, device=dev)
        t.mul_(rank + 1)
        dist.all_reduce(t)
        assert torch.all(t == world * (world + 1) / 2)
        t.zero_()
        dist.barrier()
        sync()
        tic = time.monotonic()
        for i in range(6):
            dist.all_reduce(t)
        sync()
        dt = torch.tensor((time.monotonic() - tic) / 6, dtype=torch.float64, device=dev)
        dist.all_reduce(dt, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        MiB=mb,
                        mean_ms=dt.item() * 1000,
                        alg_GB_s=t.numel() * 4 / dt.item() / 1e9,
                    )
                ),
                flush=True,
            )
        del t
    # CPU or GPU. Variable valid length, loss masking and a SUM reduction across ranks.
    torch.manual_seed(871)
    p = torch.nn.Parameter(torch.tensor([0.2, 0.3], device=dev, dtype=torch.float64))
    opt = torch.optim.AdamW([p], lr=1e-4)

    def update():
        opt.zero_grad(set_to_none=True)
        x = torch.arange(1, rank + 3, dtype=p.dtype, device=dev)
        n = world * (world + 3) // 2
        loss = ((p[0] * x + p[1] - 1) ** 2).sum() / n
        loss.backward()
        dist.all_reduce(p.grad)
        z = torch.cat(
            [torch.arange(1, i + 3, dtype=p.dtype, device=dev) for i in range(world)]
        )
        d = 2 * (p.detach()[0] * z + p.detach()[1] - 1)
        truth = torch.stack([(d * z).mean(), d.mean()])
        torch.testing.assert_close(p.grad, truth, rtol=1e-9, atol=1e-10)
        opt.step()

    update()
    with tempfile.TemporaryDirectory() as path:
        fp = Path(path) / "test.pt"
        torch.save((p.detach().clone(), opt.state_dict()), fp)
        update()
        expected = p.detach().clone()
        weight, st = torch.load(fp, weights_only=True, map_location=dev)
        with torch.no_grad():
            p.copy_(weight)
        opt.load_state_dict(st)
        update()
        torch.testing.assert_close(p, expected, rtol=0, atol=0)
        dist.barrier()
        if not rank:
            print(
                "PASS gradient and AdamW resume on a toy tensor, not a 9B training run",
                flush=True,
            )
finally:
    dist.destroy_process_group()
