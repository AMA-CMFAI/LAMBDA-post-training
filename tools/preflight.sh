#!/usr/bin/env bash
# On each allocated GPU host. Never invoked at install time.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
MODE="${1:-inventory}"
case "$MODE" in
 inventory)
   hostname
   nvidia-smi --query-gpu=index,name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv
   nvidia-smi topo -m
   for k in p r w; do nvidia-smi topo -p2p "$k"; done
   python3 check_cuda_p2p.py
   python3 - <<'PY'
import torch,transformers
print('torch',torch.__version__,torch.version.cuda,torch.cuda.get_arch_list(),'NCCL',torch.cuda.nccl.version(),'Transformers',transformers.__version__)
n=torch.cuda.device_count();assert n==8,n
bad=[(i,j) for i in range(n) for j in range(n) if i!=j and not torch.cuda.can_device_access_peer(i,j)]
print('unavailable directions',bad)
for i in range(n):
 print(i,torch.cuda.get_device_capability(i),torch.cuda.get_device_name(i))
 a=torch.eye(64,dtype=torch.bfloat16,device=f'cuda:{i}')
 assert torch.equal(a@a,a)
PY
   df -hP .; free -h
   ;;
 single)
   unset SMOKE_CPU
   timeout 360 python3 -m torch.distributed.run --standalone --nproc_per_node=8 collective.py
   ;;
 dual)
   unset SMOKE_CPU
   : "${MASTER_ADDR:?set private address of node 0}" "${NODE_RANK:?set 0 or 1}" "${MASTER_PORT:?set a permitted free port}"
   [[ $NODE_RANK = 0 || $NODE_RANK = 1 ]]
   timeout 480 python3 -m torch.distributed.run --nnodes=2 --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" --nproc_per_node=8 collective.py
   ;;
 *) echo 'inventory | single | dual' >&2;exit 2;;
esac
