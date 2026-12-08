import numpy as np, PIL
from PIL import Image
from ocr_scanner.page.convert import to_rgb, to_rgb8
print("Pillow", PIL.__version__)
def show(name, im):
    for fn in (to_rgb, to_rgb8):
        try:
            o = fn(im); a = np.asarray(o)
            print(f"{name:28s} {fn.__name__:7s} mode={o.mode} size={o.size} min={a.min()} max={a.max()} px0={a.reshape(-1,a.shape[-1] if a.ndim==3 else 1)[0].tolist()}")
        except Exception as e:
            print(f"{name:28s} {fn.__name__:7s} RAISES {type(e).__name__}: {e}")
# 16-bit grey
a16 = (np.linspace(0, 65535, 256).astype(np.uint16)[None].repeat(4,0))
show("I;16 ramp", Image.fromarray(a16, "I;16"))
show("I;16B", Image.fromarray(a16).convert("I").convert("I;16B") if False else Image.frombytes("I;16B",(256,4),a16.astype('>u2').tobytes()))
# I with 12-bit values
show("I 0..4095", Image.fromarray(np.linspace(0,4095,256).astype(np.int32)[None].repeat(4,0), "I"))
show("I constant 300", Image.fromarray(np.full((4,4),300,np.int32), "I"))
show("I 0..1 (binary)", Image.fromarray(np.array([[0,1],[1,0]],np.int32), "I"))
show("F 0..1", Image.fromarray(np.linspace(0,1,16,dtype=np.float32).reshape(4,4), "F"))
show("F 0..0.5", Image.fromarray(np.linspace(0,0.5,16,dtype=np.float32).reshape(4,4), "F"))
show("F 100..200", Image.fromarray(np.linspace(100,200,16,dtype=np.float32).reshape(4,4), "F"))
show("F const 0.8", Image.fromarray(np.full((4,4),0.8,np.float32), "F"))
show("F with nan", Image.fromarray(np.array([[np.nan,1.0],[0.5,0.0]],np.float32), "F"))
show("F with -inf/inf", Image.fromarray(np.array([[-np.inf,np.inf],[0.5,0.0]],np.float32), "F"))
show("RGBA transparent black", Image.new("RGBA",(4,4),(0,0,0,0)))
show("LA", Image.new("LA",(4,4),(10,255)))
show("PA", Image.new("RGBA",(4,4),(10,20,30,0)).convert("PA") if True else None)
show("P with transparency", (lambda im: (im.info.__setitem__("transparency",0), im)[1])(Image.new("P",(4,4),0)))
show("CMYK white", Image.new("CMYK",(4,4),(0,0,0,0)))
show("1", Image.new("1",(4,4),1))
show("YCbCr", Image.new("YCbCr",(4,4),(128,128,128)))
for m in ("LAB","HSV","RGBX","RGBa","La","I;16L","I;16N"):
    try:
        im = Image.new(m,(4,4))
    except Exception as e:
        print(m, "cannot create", e); continue
    show(m, im)
show("zero size I;16", Image.new("I;16",(0,0)))
show("zero size F", Image.new("F",(0,0)))
