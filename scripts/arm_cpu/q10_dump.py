import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_probe import PleRows, PleTable, feed_ple, load_runtime, reset

GGUF = str(Path.home() / "models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf")
N = 33
CAPTURE = (8, 16, 32)
ids = [int(t) for t in torch.randint(100, 150000, (N,), generator=torch.Generator().manual_seed(7))]
hasher = PleRows(GGUF)
art, out_path = sys.argv[1], sys.argv[2]
GGUF_PATH = str(Path.home() / "models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf")
rt, b = load_runtime(Path(art))
reset(b)
b["paged_state.query_start_loc"][0], b["paged_state.query_start_loc"][-1] = 0, 1
rt._prepare_bound(b)
table = PleTable(GGUF_PATH) if "ple_table_rows" in b else None
got = {}
for step in range(N):
    b["input_ids"].fill_(ids[step])
    feed_ple(b, hasher.rows(ids[step]), table)
    b["paged_state.seq_lens"].fill_(step)
    b["paged_state.slot_mapping"].fill_(max(step - 1, 0))
    rt._launch_bound(b)
    if step in CAPTURE:
        got[f"logits{step}"] = b["logits"].float().flatten().clone()
        got[f"gdn{step}"] = b["gdn_state.recurrent"].float().clone()
torch.save(got, out_path)
rt.close()
print("DUMPED", out_path)
