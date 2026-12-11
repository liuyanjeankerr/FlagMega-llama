"""llama-server slot save/restore through the FlagMega provider (exercises cache_r's layout conversion).

R1 prompt P -> O1; save slot 0. R2 P+O1 -> O2 (continues the live state). R3 an unrelated prompt (overwrites
the state). Restore slot 0. R4 P+O1 -> O4: must equal O2 and reuse the restored tokens. Erase, R5 P+O1 from
scratch for reference.
"""
import json
import sys
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"


def post(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def complete(prompt, n):
    r = post("/completion", {"prompt": prompt, "n_predict": n, "temperature": 0, "top_k": 1, "cache_prompt": True,
                             "id_slot": 0, "seed": 1})
    t = r.get("timings", {})
    print(f"  prompt_n={t.get('prompt_n')} cached={r.get('tokens_cached')} pp={t.get('prompt_per_second', 0):.1f} "
          f"tg={t.get('predicted_per_second', 0):.2f}", flush=True)
    return r["content"]


P = ("The history of the printing press begins in the fifteenth century, when Johannes Gutenberg in Mainz "
     "combined movable metal type, an oil-based ink and a screw press adapted from wine making. " * 6)
Q = "List three prime numbers greater than one hundred and explain how you checked them."

print("R1 P", flush=True)
o1 = complete(P, 32)
print(" ", repr(o1))
print("save", post("/slots/0?action=save", {"filename": "fm_slot0.bin"}), flush=True)
print("R2 P+O1", flush=True)
o2 = complete(P + o1, 32)
print(" ", repr(o2))
print("R3 Q", flush=True)
o3 = complete(Q, 16)
print(" ", repr(o3))
print("restore", post("/slots/0?action=restore", {"filename": "fm_slot0.bin"}), flush=True)
print("R4 P+O1 after restore", flush=True)
o4 = complete(P + o1, 32)
print(" ", repr(o4))
print("erase", post("/slots/0?action=erase", {}), flush=True)
print("R5 P+O1 from scratch", flush=True)
o5 = complete(P + o1, 32)
print(" ", repr(o5))
print("RESULT restore==live:", o4 == o2, " scratch==live:", o5 == o2, flush=True)
