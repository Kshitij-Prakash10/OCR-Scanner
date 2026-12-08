import glob, numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
torch.set_num_threads(4)
import ocr_scanner.handwriting as H
hw = H.HandwritingReader()
texts = ["10 mg 10 mg 10 mg", "1 1 1 1 1 1", "2.5 mg / 2.5 mg / 2.5 mg", "5 mg 5 mg", "Take 1 tab, 1 tab, 1 tab"]
fonts = sorted(glob.glob('/home/user/testwork/data/fonts/*.ttf'))
def render(t, f):
    font = ImageFont.truetype(f, 56); w = int(font.getlength(t)) + 80
    im = Image.new('RGB', (w, 110), 'white'); ImageDraw.Draw(im).text((40, 20), t, fill='black', font=font); return np.asarray(im)
crops = [(t, f.split('/')[-1][:12], render(t, f)) for f in fonts for t in texts]
for nr in (4, 0):
    H.NO_REPEAT = nr  # read at call time in HandwritingReader.read
    out = hw.read([c for _, _, c in crops])
    exact = sum(o[0] == t for (t, _, _), o in zip(crops, out))
    print(f"no_repeat_ngram_size={nr}: exact {exact}/{len(crops)}")
    for (t, fn, _), (o, c) in zip(crops, out):
        if not t.startswith(("10 mg", "1 1")): print('   ', fn, repr(t), '->', repr(o), round(c, 3))
