import json
import statistics
import sys
import time
import torch
from recur_model.configuration_recur import RecurConfig
from recur_model.modeling_recur import vanilla

mode = sys.argv[1]
with open("configs2/vanilla_60/model.json") as source:
    config = json.load(source)
config.update(d_model=64, dim_feedforward=256)
torch.manual_seed(42)
model = vanilla(RecurConfig.from_legacy(config)).cuda().train()
tokens = torch.randint(config["vocab_size"], (1, 2048), device="cuda")
optimizer = torch.optim.AdamW(model.parameters(), fused=True)
torch.cuda.synchronize()
start = time.perf_counter()
model = torch.compile(model, mode=mode)
def step():
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(input_ids=tokens, labels=tokens).loss
    loss.backward()
    optimizer.step()
    return loss.detach()
loss = step()
torch.cuda.synchronize()
print(mode, "first", time.perf_counter()-start, "loss", loss.item(), flush=True)
for _ in range(5):
    step()
torch.cuda.synchronize()
times = []
for _ in range(20):
    start = time.perf_counter()
    loss = step()
    torch.cuda.synchronize()
    times.append(time.perf_counter()-start)
print(mode, "median", statistics.median(times), "tokens/s", 40960/sum(times), "loss", loss.item(), "torch", torch.__version__, flush=True)
