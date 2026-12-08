# Candidate fix for false orientation turns: accept a turn k only if the recogniser reads the turned
# image more confidently than the unturned one (generalises orientation.flip_margin to all k).
import glob, numpy as np, torch, time
from PIL import Image
torch.set_num_threads(2)
from ocr_scanner.scanner import Scanner
from ocr_scanner import orientation as O
s = Scanner(page_scanner=False)
def score(arr):
    h, w = arr.shape[:2]; f = min(1.0, 1600 / max(h, w))
    if f < 1: arr = np.asarray(Image.fromarray(arr).resize((int(w*f), int(h*f))))
    boxes, _ = s.ocr.detect(arr)
    if not len(boxes): return 0.0
    area = (boxes[:, 2]-boxes[:, 0])*(boxes[:, 3]-boxes[:, 1]); sel = boxes[np.argsort(-area)[:48]]
    crops = [arr[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] for x0, y0, x1, y1 in sel]
    return float(np.mean([c for _, c in s.ocr.rec(crops)]))
def evaluate(name, items):
    turned = kept_correct = 0; n = 0
    for arr, true_k in items:
        n += 1
        k, c = O.predict_k(s.orient, arr)
        if not (k and c >= 0.6):
            if true_k == 0: kept_correct += 1
            continue
        turned += 1
        s0, sk = score(arr), score(O.upright(arr, k))
        final = k if sk > s0 else 0
        if final == true_k: kept_correct += 1
    print(f"{name}: n={n} classifier turned {turned}; correct after verification {kept_correct}/{n}", flush=True)
iam = [(np.asarray(Image.open(f).convert('RGB')), 0) for f in sorted(glob.glob('/home/user/testwork/data/iam_line/*.jpg'))]
dose = [(np.asarray(Image.open(f).convert('RGB')), 0) for f in sorted(glob.glob('/home/user/testwork/data/synth_doses/*.png'))]
pages = []
for f in ['/home/user/OCR-Scanner/src/ocr_scanner/samples/photo_page.jpg', '/home/user/OCR-Scanner/src/ocr_scanner/samples/printed_receipt.png',
          '/home/user/testwork/data/funsd/funsd_test_00.jpg', '/home/user/testwork/data/sroie/sroie_test_000.jpg',
          '/home/user/testwork/data/doclaynet/doclaynet_test_2001.png', '/home/user/testwork/data/funsd/funsd_test_15.jpg']:
    try: a = np.asarray(Image.open(f).convert('RGB'))
    except FileNotFoundError: a = np.asarray(Image.open(f.replace('.png', '.jpg')).convert('RGB'))
    for k in (0, 1, 2, 3): pages.append((np.ascontiguousarray(np.rot90(a, k)), k))
t = time.time()
evaluate("pages x {0,90,180,270}", pages)
evaluate("dose single lines", dose)
evaluate("IAM single lines", iam)
print("seconds", round(time.time()-t, 1))
