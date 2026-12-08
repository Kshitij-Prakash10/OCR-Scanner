# Orientation classifier on single-line crops: effect of letterbox padding colour and of a page-shaped canvas.
import glob, json, numpy as np, torch, cv2
from PIL import Image
torch.set_num_threads(2)
from ocr_scanner import orientation as O
m = O.load_orient()
def lb(img, pad):
    h, w = img.shape[:2]; s = 512 / max(h, w)
    nh, nw = max(1, int(round(h*s))), max(1, int(round(w*s)))
    out = np.full((512, 512, 3), pad, np.uint8); oy, ox = (512-nh)//2, (512-nw)//2
    out[oy:oy+nh, ox:ox+nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return out
@torch.no_grad()
def pk(x):
    p = torch.softmax(O.logits_k(m, O.to_tensor([x])), 1)[0]; k = int(p.argmax()); return k, float(p[k])
def canvas(img):  # paste onto a white portrait page (aspect 1:1.41), line width = 80% of page width
    h, w = img.shape[:2]; W = int(w / 0.8); H = int(W * 1.414)
    c = np.full((H, W, 3), 255, np.uint8); y = H // 3; x = (W - w)//2; c[y:y+h, x:x+w] = img; return c
res = {}
for name, files in [("iam", sorted(glob.glob('/home/user/testwork/data/iam_line/*.jpg'))),
                    ("dose", sorted(glob.glob('/home/user/testwork/data/synth_doses/*.png')))]:
    stats = {"n": 0, "black": 0, "white": 0, "canvas": 0}
    aspects = []
    for f in files:
        img = np.asarray(Image.open(f).convert("RGB")); h, w = img.shape[:2]; aspects.append(w/h)
        stats["n"] += 1
        for key, x in (("black", lb(img, 0)), ("white", lb(img, 255)), ("canvas", lb(canvas(img), 0))):
            k, c = pk(x)
            if k and c >= 0.6: stats[key] += 1
        # sanity: our black letterbox equals the library's
        assert (lb(img, 0) == O.letterbox(img)).all()
    stats["aspect_median"] = float(np.median(aspects)); stats["aspect_min"] = float(np.min(aspects))
    res[name] = stats; print(name, stats, flush=True)
# blank / degenerate images
for f in ['blank_white_1000x1400.png', 'wide_strip_12000x20.png', 'huge_text_400px.png']:
    img = np.asarray(Image.open('/home/user/testwork/data/synth_edge/'+f).convert("RGB"))
    print(f, img.shape, 'black-pad', pk(lb(img, 0)), 'white-pad', pk(lb(img, 255)))
blank = np.full((300, 3000, 3), 255, np.uint8); print('blank 3000x300', pk(lb(blank, 0)), pk(lb(blank, 255)))
json.dump(res, open('exp_orient.json', 'w'))
