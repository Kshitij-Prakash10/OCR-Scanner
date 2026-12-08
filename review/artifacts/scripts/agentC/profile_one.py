import cProfile, pstats, sys, time, torch
torch.set_num_threads(int(sys.argv[2]))
from PIL import Image
from ocr_scanner import Scanner
s = Scanner()
im = Image.open(sys.argv[1]).convert("RGB")
t = time.perf_counter(); s.run(im); print("first run", time.perf_counter() - t)
pr = cProfile.Profile(); pr.enable(); t = time.perf_counter(); s.run(im); print("second run", time.perf_counter() - t); pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(25)
