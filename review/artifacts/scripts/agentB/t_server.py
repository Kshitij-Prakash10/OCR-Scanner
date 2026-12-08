import io, numpy as np
from PIL import Image
from ocr_scanner import api, server

class Fake:
    name = {"detector": "pretrained", "recogniser": "finetuned"}
    use_scanner = False
    def run(self, image):
        self.last = image
        return {"text": "", "words": [], "lines": [], "page": {"width": image.size[0], "height": image.size[1]},
                "scanner": {}, "models": self.name, "seconds": 0.0}
api._pipeline = Fake()
app = server.create_app(allowed_hosts=server.LOOPBACK_HOSTS)
c = app.test_client()
def png(size, mode="L", fmt="PNG", **kw):
    b = io.BytesIO(); Image.new(mode, size, 255 if mode in ("L","1") else (255,255,255)).save(b, fmt, **kw); return b.getvalue()
def post(data, headers=None, base="http://localhost:8000", **fields):
    r = c.post("/api/ocr", data={"image": (io.BytesIO(data), "x.png"), **fields}, content_type="multipart/form-data",
               headers=headers or {}, base_url=base)
    return r.status_code, r.mimetype, (r.get_json(silent=True) or r.get_data(as_text=True)[:80])
print("12000x600 PNG (README: 16..12000 a side)   ", post(png((12000, 600))))
print("12000x12000 1-bit PNG                       ", post(png((12000, 12000), "1")))
print("5000x5001 PNG (25.005 MP)                   ", post(png((5000, 5001), "1")))
print("7000x7000 JPEG (49 MP)                       -> size check only:", api.image_size_problem("JPEG", 7000, 7000))
print("Host evil.example                           ", post(png((100,100)), base="http://evil.example:8000"))
print("Origin other site                           ", post(png((100,100)), headers={"Origin": "http://evil.example"}))
print("Origin same, different spelling 127.0.0.1    ", post(png((100,100)), headers={"Origin": "http://127.0.0.1:8000"}))
print("TIFF                                         ", post(png((100,100), fmt="TIFF")))
print("BMP                                          ", post(png((100,100), fmt="BMP")))
print("GET /nope                                    ", (lambda r: (r.status_code, r.mimetype, r.get_json(silent=True)))(c.get("/nope", base_url="http://localhost:8000")))
# body just above the app limit (11 MB) -> JSON 413?
big = b"\0" * (11 * 1024 * 1024 + 10)
print("11 MB body                                   ", post(big))
print("10.2 MB file                                 ", post(b"\0" * (10 * 1024 * 1024 + 200 * 1024)))
# JSON body instead of multipart
r = c.post("/api/ocr", json={"image": "abc"}, base_url="http://localhost:8000"); print("JSON body                                    ", r.status_code, r.get_json())
# pipeline exception -> JSON 500?
class Boom(Fake):
    def run(self, image): raise RuntimeError("boom")
api._pipeline = Boom()
print("pipeline raises                              ", post(png((100,100))))
