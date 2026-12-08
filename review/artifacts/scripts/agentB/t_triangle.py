import numpy as np
from PIL import Image, ImageDraw
from ocr_scanner.page import geometry as geo, infer
def tri_prob(gw=128, gh=96, pts=((20,80),(108,80),(64,10))):
    im = Image.new("L",(gw,gh),0); ImageDraw.Draw(im).polygon(pts, fill=255); return np.asarray(im,float)/255
for pts in [((20,80),(108,80),(64,10)), ((10,90),(120,90),(65,5))]:
    prob = tri_prob(pts=pts)
    m = geo.clean_mask(prob)
    bp = geo.boundary_points(m, prob)
    from scipy.spatial import ConvexHull
    print("hull vertices:", len(ConvexHull(bp).vertices))
    try:
        q = geo.fit_quad(m, prob); print("fit_quad ->", None if q is None else np.round(q,1).tolist())
    except Exception as e:
        print("fit_quad RAISES", type(e).__name__, e)
