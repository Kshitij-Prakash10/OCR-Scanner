"""Test group 6: the HTTP API through Flask's test client (validation cases), then a real `ocr-scanner serve`
process for concurrency. Usage: t6_http.py client | server PORT"""
import io, json, os, struct, sys, threading, time, traceback, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from common_d import DATA, SAMPLES, RES, Writer, cer, norm

mode = sys.argv[1]
receipt = Image.open(os.path.join(SAMPLES, "printed_receipt.png")).convert("RGB")
RECEIPT_GT = "CITY CLINIC PHARMACY\nPARACETAMOL 500 MG\nTOTAL 12.50"


def enc(im, fmt, **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def png_header_only(w, h):
    """A PNG whose header declares w x h (8-bit grey) with a tiny, incomplete IDAT: a decompression-bomb probe."""
    sig = b"\x89PNG\r\n\x1a\n"
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\x00" * 1000)) + chunk(b"IEND", b"")


def png_bomb_real(w, h):
    """A complete, valid all-white PNG of w x h built row by row with a streaming compressor (tiny file)."""
    sig = b"\x89PNG\r\n\x1a\n"
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    c = zlib.compressobj(9)
    row = b"\x00" + b"\xff" * w
    data = b"".join(c.compress(row) for _ in range(h)) + c.flush()
    return sig + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) + chunk(b"IDAT", data) + chunk(b"IEND", b"")


def check_response(j):
    v = []
    for k in ("text", "lines", "words", "page", "seconds", "models", "pipeline", "preprocessing"):
        if k not in j:
            v.append(f"missing key {k}")
    if v:
        return v
    W, H = j["page"]["width"], j["page"]["height"]
    if j["text"] != "\n".join(l["text"] for l in j["lines"]):
        v.append("text != join(lines)")
    for i, l in enumerate(j["lines"]):
        for k in ("text", "box", "confidence", "low_confidence", "confirm_numbers", "script", "has_numbers"):
            if k not in l:
                v.append(f"line{i} missing {k}")
        if not 0 <= l["confidence"] <= 1:
            v.append(f"line{i} conf {l['confidence']}")
        if l["low_confidence"] != (l["confidence"] < 0.5):
            v.append(f"line{i} low_confidence mismatch")
        x0, y0, x1, y1 = l["box"]
        if not (-1 <= x0 <= x1 <= W + 1 and -1 <= y0 <= y1 <= H + 1):
            v.append(f"line{i} box outside page")
    for k, w in enumerate(j["words"]):
        if not 0 <= w["confidence"] <= 1:
            v.append(f"word{k} conf")
        if w["line"] is not None and not (0 <= w["line"] < len(j["lines"])):
            v.append(f"word{k} line index {w['line']} out of range")
        x0, y0, x1, y1 = w["box"]
        if not (-1 <= x0 <= x1 <= W + 1 and -1 <= y0 <= y1 <= H + 1):
            v.append(f"word{k} box outside page")
    # each line's text should equal the join of its words' texts (words with line == i, in order)
    for i, l in enumerate(j["lines"]):
        ws = [w["text"] for w in j["words"] if w["line"] == i]
        if sorted(" ".join(ws).split()) != sorted(l["text"].split()) and l.get("script") == "printed":
            v.append(f"line{i} words {ws} vs text {l['text']!r}")
    for k in ("quarter_turns", "orientation_confidence", "deskew_degrees", "flip_check", "deskew_requested", "deskew_applied"):
        if k not in j["preprocessing"]:
            v.append(f"preprocessing missing {k}")
    return v


if mode == "client":
    from ocr_scanner.server import create_app, LOOPBACK_HOSTS
    app = create_app(allowed_hosts=LOOPBACK_HOSTS)
    c = app.test_client()
    out = Writer("agentD_http.jsonl")

    def post(name, expect, data=None, files=None, method="post", headers=None, path="/api/ocr", **form):
        payload = dict(form)
        if files is not None:
            payload["image"] = files
        t = time.perf_counter()
        try:
            resp = getattr(c, method)(path, data=payload if method == "post" else None, content_type="multipart/form-data" if method == "post" else None,
                                      headers=headers or {})
            dt = time.perf_counter() - t
            ct = resp.headers.get("Content-Type")
            try:
                j = resp.get_json(silent=True)
            except Exception:
                j = None
            rec = {"case": name, "expect": expect, "status": resp.status_code, "content_type": ct,
                   "retry_after": resp.headers.get("Retry-After"), "allow": resp.headers.get("Allow"),
                   "json_error": (j or {}).get("error") if isinstance(j, dict) else None, "wall": dt}
            if j and resp.status_code == 200 and "text" in j:
                rec.update(text=j["text"], cer_vs_receipt=cer(norm(RECEIPT_GT, False), norm(j["text"], False)),
                           preprocessing=j["preprocessing"], page=j["page"], pipeline=j["pipeline"], models=j["models"],
                           violations=check_response(j), scripts=[l["script"] for l in j["lines"]],
                           confirm=[l["confirm_numbers"] for l in j["lines"]], has_numbers=[l["has_numbers"] for l in j["lines"]])
            elif j is not None and resp.status_code == 200:
                rec["json"] = j
            if j is None:
                rec["body"] = resp.get_data()[:200].decode("latin1")
            rec["pass"] = resp.status_code == expect
        except Exception:
            rec = {"case": name, "expect": expect, "exception": traceback.format_exc(), "pass": False}
        out.write(rec)
        print(name, rec.get("status"), "expect", expect, "PASS" if rec["pass"] else "FAIL", rec.get("json_error"), rec.get("text", "")[:60].replace("\n", " | "),
              rec.get("violations"), flush=True)
        return rec

    st = c.get("/api/ocr/status")
    out.write({"case": "status_before_load", "status": st.status_code, "json": st.get_json(), "pass": st.status_code == 200})
    print("status", st.status_code, st.get_json(), flush=True)
    jpg, png, webp = enc(receipt, "JPEG", quality=92), enc(receipt, "PNG"), enc(receipt, "WEBP", quality=90)
    post("valid_jpeg", 200, files=(io.BytesIO(jpg), "r.jpg"))
    st = c.get("/api/ocr/status")
    out.write({"case": "status_after_load", "status": st.status_code, "json": st.get_json(), "pass": st.status_code == 200})
    print("status", st.status_code, st.get_json(), flush=True)
    post("valid_png", 200, files=(io.BytesIO(png), "r.png"))
    post("valid_webp", 200, files=(io.BytesIO(webp), "r.webp"))
    post("valid_png_named_txt", 200, files=(io.BytesIO(png), "r.txt"))
    post("lossless_webp", 200, files=(io.BytesIO(enc(receipt, "WEBP", lossless=True)), "r.webp"))
    post("missing_field", 400, other=(io.BytesIO(png), "r.png"))
    post("no_body", 400)
    post("empty_file", 400, files=(io.BytesIO(b""), "e.png"))
    post("non_image_text", 400, files=(io.BytesIO(b"hello, this is not an image\n" * 50), "x.png"))
    post("truncated_png", 400, files=(io.BytesIO(png[: len(png) // 2]), "t.png"))
    post("truncated_jpeg", 400, files=(io.BytesIO(jpg[: len(jpg) // 2]), "t.jpg"))
    post("gif", 400, files=(io.BytesIO(enc(receipt.convert("P"), "GIF")), "g.gif"))
    post("bmp", 400, files=(io.BytesIO(enc(receipt, "BMP")), "b.bmp"))
    post("tiff", 400, files=(io.BytesIO(enc(receipt, "TIFF")), "t.tiff"))
    big = os.urandom(10 * 1024 * 1024 + 100_000)
    post("over_10MB_random", 413, files=(io.BytesIO(big), "big.png"))
    post("over_12MB_body", 413, files=(io.BytesIO(os.urandom(12 * 1024 * 1024)), "big.png"))
    # a real >10 MB PNG (noise)
    noise = Image.fromarray((np.random.default_rng(0).random((2000, 2000, 3)) * 255).astype(np.uint8))
    nb = enc(noise, "PNG")
    post(f"over_10MB_real_png_{len(nb)}B", 413 if len(nb) > 10 * 1024 * 1024 else 200, files=(io.BytesIO(nb), "n.png"))
    post("15x15", 400, files=(io.BytesIO(enc(Image.new("RGB", (15, 15), "white"), "PNG")), "s.png"))
    post("16x16", 200, files=(io.BytesIO(enc(Image.new("RGB", (16, 16), "white"), "PNG")), "s.png"))
    post("16x15", 400, files=(io.BytesIO(enc(Image.new("RGB", (16, 15), "white"), "PNG")), "s.png"))
    post("12000x600_png", 200, files=(io.BytesIO(enc(Image.new("L", (12000, 600), 255), "PNG")), "w.png"))
    post("12001x601_png", 400, files=(io.BytesIO(enc(Image.new("L", (12001, 601), 255), "PNG")), "w.png"))
    post("12000x20_png_too_narrow", 400, files=(io.BytesIO(enc(Image.new("L", (12000, 20), 255), "PNG")), "w.png"))
    post("jpeg_8000x7000_56MP", 400, files=(io.BytesIO(enc(Image.new("L", (8000, 7000), 255), "JPEG")), "j.jpg"))
    post("jpeg_7000x7000_49MP", 200, files=(io.BytesIO(enc(Image.new("L", (7000, 7000), 255), "JPEG")), "j.jpg"))
    hb = png_header_only(60000, 60000)
    post(f"bomb_png_header_60000x60000_{len(hb)}B", 400, files=(io.BytesIO(hb), "bomb.png"))
    hb2 = png_header_only(11000, 11000)
    post(f"bomb_png_header_11000x11000_{len(hb2)}B", 400, files=(io.BytesIO(hb2), "bomb.png"))
    rb = png_bomb_real(5000, 5000)  # 25 MP exactly: within limit
    post(f"valid_png_5000x5000_white_{len(rb)}B", 200, files=(io.BytesIO(rb), "b.png"))
    rb2 = png_bomb_real(5001, 5000)
    post(f"png_5001x5000_over_25MP_{len(rb2)}B", 400, files=(io.BytesIO(rb2), "b.png"))
    post("scanner_1_deskew_1", 200, files=(io.BytesIO(jpg), "r.jpg"), scanner="1", deskew="1")
    post("scanner_true_deskew_yes", 200, files=(io.BytesIO(jpg), "r.jpg"), scanner="true", deskew="yes")
    post("scanner_2_invalid", 400, files=(io.BytesIO(jpg), "r.jpg"), scanner="2")
    post("deskew_abc_invalid", 400, files=(io.BytesIO(jpg), "r.jpg"), deskew="abc")
    photo = open(os.path.join(SAMPLES, "photo_page.jpg"), "rb").read()
    post("photo_page_scanner_1", 200, files=(io.BytesIO(photo), "p.jpg"), scanner="1")
    post("rotated90_png", 200, files=(io.BytesIO(enc(receipt.rotate(90, expand=True), "PNG")), "r.png"))
    exif6 = open(os.path.join(DATA, "synth_edge", "receipt_exif6.jpg"), "rb").read()
    post("exif6_jpeg", 200, files=(io.BytesIO(exif6), "e.jpg"))
    post("rgba_png", 200, files=(io.BytesIO(enc(receipt.convert("RGBA"), "PNG")), "a.png"))
    post("i16_png", 200, files=(io.BytesIO(enc(Image.fromarray(np.asarray(receipt.convert("L")).astype(np.uint16) * 257, "I;16"), "PNG")), "i.png"))
    post("cmyk_jpeg", 200, files=(io.BytesIO(enc(receipt.convert("CMYK"), "JPEG")), "c.jpg"))
    post("GET_api_ocr_wrong_method", 405, method="get")
    post("PUT_api_ocr_wrong_method", 405, method="put")
    post("DELETE_api_ocr_wrong_method", 405, method="delete")
    post("POST_status_wrong_method", 405, path="/api/ocr/status", files=(io.BytesIO(png), "r.png"))
    post("unknown_path", 404, path="/api/nope", method="get")
    post("foreign_origin", 403, files=(io.BytesIO(png), "r.png"), headers={"Origin": "http://evil.example"})
    post("same_origin", 200, files=(io.BytesIO(png), "r.png"), headers={"Origin": "http://localhost"})
    post("foreign_host_header", 421, files=(io.BytesIO(png), "r.png"), headers={"Host": "evil.example"})
    # two concurrent requests through the test client (threads)
    res = {}
    def worker(k):
        cc = app.test_client()
        t = time.perf_counter()
        r = cc.post("/api/ocr", data={"image": (io.BytesIO(photo), "p.jpg"), "scanner": "1"}, content_type="multipart/form-data")
        res[k] = (r.status_code, r.headers.get("Retry-After"), time.perf_counter() - t)
    for n in (2, 5):
        res.clear()
        ths = [threading.Thread(target=worker, args=(k,)) for k in range(n)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        out.write({"case": f"concurrent_{n}_testclient", "results": res.copy()})
        print("concurrent", n, res, flush=True)
    print("DONE")

elif mode == "server":
    import urllib.request, uuid
    port = int(sys.argv[2])
    out = Writer("agentD_http_server.jsonl")
    base = f"http://127.0.0.1:{port}"

    def mp(fields, files):
        bnd = uuid.uuid4().hex
        body = b""
        for k, v in fields.items():
            body += f"--{bnd}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
        for k, (fn, data) in files.items():
            body += f"--{bnd}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fn}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode() + data + b"\r\n"
        body += f"--{bnd}--\r\n".encode()
        return body, f"multipart/form-data; boundary={bnd}"

    def req(name, fields=None, files=None, method="POST", path="/api/ocr"):
        t = time.perf_counter()
        if method == "POST":
            body, ct = mp(fields or {}, files or {})
            rq = urllib.request.Request(base + path, data=body, method="POST", headers={"Content-Type": ct})
        else:
            rq = urllib.request.Request(base + path, method=method)
        try:
            with urllib.request.urlopen(rq, timeout=300) as r:
                st, hdr, data = r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            st, hdr, data = e.code, dict(e.headers), e.read()
        except Exception as e:
            return {"case": name, "exception": repr(e), "wall": time.perf_counter() - t}
        try:
            j = json.loads(data)
        except Exception:
            j = None
        rec = {"case": name, "status": st, "retry_after": hdr.get("Retry-After"), "content_type": hdr.get("Content-Type"),
               "wall": time.perf_counter() - t, "error": j.get("error") if isinstance(j, dict) else None,
               "text": j.get("text") if isinstance(j, dict) else None, "body": None if j is not None else data[:200].decode("latin1")}
        return rec

    print(req("status", method="GET", path="/api/ocr/status"), flush=True)
    photo = open(os.path.join(SAMPLES, "photo_page.jpg"), "rb").read()
    png = enc(receipt, "PNG")
    r = req("first_post_loads_models", files={"image": ("r.png", png)}); out.write(r); print(r, flush=True)
    for n in (2, 6):
        res = []
        def w(k):
            res.append(req(f"concurrent{n}_{k}", fields={"scanner": "1"}, files={"image": ("p.jpg", photo)}))
        ths = [threading.Thread(target=w, args=(k,)) for k in range(n)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        for r in res:
            out.write(r)
        print(n, [(r.get("status"), r.get("retry_after"), round(r.get("wall", 0), 1)) for r in res], flush=True)
    r = req("over_10MB_real_server", files={"image": ("b.png", os.urandom(10 * 1024 * 1024 + 50_000))}); out.write(r); print(r, flush=True)
    r = req("over_33MB_real_server", files={"image": ("b.png", os.urandom(33 * 1024 * 1024))}); out.write(r); print({k: r.get(k) for k in ("status", "error", "body", "exception")}, flush=True)
    r = req("GET_wrong_method_server", method="GET"); out.write(r); print(r, flush=True)
    print("DONE")
