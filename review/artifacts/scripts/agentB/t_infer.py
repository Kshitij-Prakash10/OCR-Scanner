import numpy as np, logging, time
logging.basicConfig(level=logging.WARNING)
from PIL import Image
from ocr_scanner.page import infer
def run(name, im, mode="gray"):
    t=time.time()
    try:
        r = infer.scan(im, mode)
        print(f"{name:34s} found={r['page_found']} method={r['method']} conf={r['confidence']} out={r['image'].size} {r['image'].mode} corners={np.round(np.array(r['corners']),1).tolist()} ({time.time()-t:.2f}s)")
    except Exception as e:
        print(f"{name:34s} RAISES {type(e).__name__}: {e}")
rng = np.random.default_rng(0)
run("1x1", Image.new("RGB",(1,1),(255,255,255)))
run("2x1 bw mode", Image.new("RGB",(2,1)), "bw")
run("8x8 color", Image.new("RGB",(8,8),(30,30,30)), "color")
run("31x2000", Image.new("RGB",(31,2000),(200,200,200)))
run("40000x40 (aspect 1000)", Image.new("RGB",(40000,40),(200,200,200)))
run("noise 640x480", Image.fromarray(rng.integers(0,256,(480,640,3),dtype=np.uint8)))
syn = Image.open("/home/user/OCR-Scanner/tests/data/synthetic_photo_200004.png"); syn.load()
print("synthetic size", syn.size, syn.mode)
run("synthetic photo", syn)
run("synthetic photo RGBA alpha 0 border", syn.convert("RGBA"))
big = syn.resize((syn.size[0]*4, syn.size[1]*4))
run("synthetic photo x4 (>WORK_SIDE)", big)
run("synthetic rotated 90 expand", syn.rotate(90, expand=True))
run("synthetic I;16", Image.fromarray((np.asarray(syn.convert('L')).astype(np.uint16)*257)))
run("bad mode", syn, "grey")
