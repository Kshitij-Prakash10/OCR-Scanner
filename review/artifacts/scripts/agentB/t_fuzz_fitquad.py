import numpy as np, traceback, collections, warnings
warnings.simplefilter("ignore")
from PIL import Image, ImageDraw
from ocr_scanner.page import geometry as geo, infer
rng = np.random.default_rng(1)
errs = collections.Counter(); ex = {}
N=3000
for i in range(N):
    gw, gh = int(rng.integers(8, 129)), int(rng.integers(8, 129))
    im = Image.new("L",(gw,gh),0); d = ImageDraw.Draw(im)
    kind = i % 4
    if kind == 0:   # random polygon 3..6 vertices, possibly off-frame
        n = int(rng.integers(3,7)); pts = [tuple(map(float, rng.uniform(-0.3,1.3,2)*[gw,gh])) for _ in range(n)]
        d.polygon(pts, fill=255)
    elif kind == 1: # right triangle with 45 deg hypotenuse
        a = int(rng.integers(6, min(gw,gh)+1)); x0,y0 = int(rng.integers(0,gw-a+1)), int(rng.integers(0,gh-a+1))
        d.polygon([(x0,y0),(x0+a,y0),(x0,y0+a)], fill=255)
    elif kind == 2: # axis aligned rect
        x0,y0 = rng.integers(0,gw//2), rng.integers(0,gh//2); d.rectangle([x0,y0,rng.integers(x0,gw),rng.integers(y0,gh)], fill=255)
    else:           # noise blob
        a = (rng.random((gh,gw))>0.4).astype(np.uint8)*255; im = Image.fromarray(a)
    prob = np.asarray(im, float)/255
    if rng.random() < 0.5: prob = np.clip(prob*rng.uniform(0.6,1)+rng.normal(0,0.1,prob.shape),0,1)
    W, H = gw*int(rng.integers(1,20)), gh*int(rng.integers(1,20))
    img = Image.new("RGB",(W,H),(int(rng.integers(0,256)),)*3)
    try:
        r = infer.detect_from_prob(img, prob, refine=bool(rng.random()<0.5))
        if r["page_found"]:
            q = np.asarray(r["corners"]); geo.warp(img, q)
    except Exception as e:
        k = f"{type(e).__name__}: {str(e)[:80]}"; errs[k]+=1
        if k not in ex: ex[k] = (i, kind, gw, gh, traceback.format_exc(limit=-2))
print("runs", N, "errors", sum(errs.values()))
for k,v in errs.items(): print(v, k); print(ex[k][:4]); print(ex[k][4])
