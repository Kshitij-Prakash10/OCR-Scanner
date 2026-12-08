import numpy as np, traceback
from PIL import Image
from ocr_scanner.page import geometry as geo
from ocr_scanner.page import infer
def run(name, f):
    try: print(name, "->", f())
    except Exception as e: print(name, "-> RAISES", type(e).__name__, e)
sq = np.array([[10,10],[90,10],[90,90],[10,90]], float)
run("order_corners shuffled square", lambda: geo.order_corners(sq[[2,0,3,1]]).tolist())
# 45-degree diamond: two corners tie on x+y? diamond centred (50,50): (50,0),(100,50),(50,100),(0,50): sums 50,150,150,50 -> tie
d = np.array([[50,0],[100,50],[50,100],[0,50]], float)
run("order_corners diamond", lambda: geo.order_corners(d[[2,1,0,3]]).tolist())
# page rotated 60 deg: where does 'TL' end up?
def rot(q, deg, c=(500,500)):
    t=np.radians(deg); R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]); return (q-c)@R.T+c
page = np.array([[300,200],[700,200],[700,800],[300,800]], float)  # portrait 400x600, TL first
for deg in (0, 30, 44, 46, 60, -46):
    q = geo.order_corners(rot(page, deg))
    run(f"rotated {deg:+d} deg: output_size (w,h)", lambda: geo.output_size(q))
# degenerate quads
coll = np.array([[0,0],[10,0],[20,0],[30,0]], float)
run("homography collinear", lambda: geo.homography(np.array([[0,0],[8,0],[8,8],[0,8]],float), coll))
run("warp collinear", lambda: geo.warp(Image.new("RGB",(50,50)), coll).size)
dup = np.array([[5,5],[5,5],[40,40],[5,40]], float)
run("warp duplicate corner", lambda: geo.warp(Image.new("RGB",(50,50)), dup).size)
run("output_size point quad", lambda: geo.output_size(np.zeros((4,2))))
run("is_convex dup", lambda: geo.is_convex(dup))
run("is_convex bowtie", lambda: geo.is_convex(np.array([[0,0],[10,10],[10,0],[0,10]],float)))
run("angles dup", lambda: geo.angles(dup).tolist())
# huge quad output size cap
run("output_size huge", lambda: geo.output_size(np.array([[0,0],[1e6,0],[1e6,1],[0,1]],float)))
# very elongated quad: long 2000 cap, short side
run("output_size 10000x5", lambda: geo.output_size(np.array([[0,0],[10000,0],[10000,5],[0,5]],float)))
# fit_quad on empty / full / thin masks
for nm, prob in [("all zero", np.zeros((96,128))), ("all one", np.ones((96,128))), ("thin line", np.pad(np.ones((1,100)),((47,48),(14,14)))),
                 ("single col", np.pad(np.ones((96,1)),((0,0),(60,67)))), ("tiny grid 8x8 full", np.ones((8,8))) ]:
    m = geo.clean_mask(prob)
    run(f"fit_quad {nm}", lambda: (None if (r:=geo.fit_quad(m, prob)) is None else np.round(r,2).tolist()))
    run(f"detect_from_prob {nm}", lambda: {k:(v if not isinstance(v,np.ndarray) else np.round(v,1).tolist()) for k,v in infer.detect_from_prob(Image.new('RGB',(prob.shape[1]*10,prob.shape[0]*10),(200,200,200)), prob, refine=True).items() if k!='coherence'})
# NaN prob
p = np.ones((96,128))*0.0; p[20:70,30:100]=1; p[0,0]=np.nan
run("detect_from_prob NaN in prob", lambda: infer.detect_from_prob(Image.new('RGB',(1280,960),(200,200,200)), p, refine=False)["page_found"])
