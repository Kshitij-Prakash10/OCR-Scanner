import json, os, sys, time, torch
from PIL import Image
from ocr_scanner import Scanner
t = time.perf_counter(); s = Scanner(); load = time.perf_counter() - t
imgs = sys.argv[1:]
out = {"load_s": round(load, 2), "runs": []}
for th in (1, 2, 4):
    torch.set_num_threads(th)
    for p in imgs:
        im = Image.open(p).convert("RGB")
        ts = []
        for _ in range(2):
            t = time.perf_counter(); s.run(im); ts.append(round(time.perf_counter() - t, 2))
        out["runs"].append({"threads": th, "image": os.path.basename(p), "seconds": ts})
        print(th, os.path.basename(p), ts, os.getloadavg(), flush=True)
json.dump(out, open("/home/user/testwork/results/agentC_timing_threads.json", "w"), indent=1)
