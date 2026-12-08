"""Pengendali browser: memainkan game Speed Draw lewat Playwright.

Kontrol UI (roda warna, slider terang/opacity/ukuran, tombol tool & ujung kuas) dioperasikan dengan mouse asli.
Goresan dikirim sebagai PointerEvent bertipe "pen" (dengan tekanan) ke kanvas #stroke, persis seperti stylus.
"""
import base64, io, math, re, time
from typing import Dict, List, Optional
import numpy as np
from PIL import Image

from .analyse import CANVAS
from .levels import TOOL_RM

JS = r"""
(() => {
  const $ = id => document.getElementById(id);
  const rect = id => { const b = $(id).getBoundingClientRect(); return {x: b.left, y: b.top, w: b.width, h: b.height}; };
  const pe = (type, x, y, p) => new PointerEvent(type, {pointerId: 7, pointerType: 'pen', isPrimary: true, pressure: p,
      clientX: x, clientY: y, button: type === 'pointerdown' ? 0 : -1, buttons: type === 'pointerup' ? 0 : 1, bubbles: true, cancelable: true});
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  // setPointerCapture gagal untuk event sintetis; abaikan saja supaya roda warna & slider bisa dioperasikan lewat JS
  Element.prototype.setPointerCapture = function () {};
  const me = (type, x, y) => new PointerEvent(type, {pointerId: 1, pointerType: 'mouse', isPrimary: true, pressure: .5,
      clientX: x, clientY: y, button: 0, buttons: type === 'pointerup' ? 0 : 1, bubbles: true, cancelable: true});
  const press = (id, x, y) => { const e = $(id); e.dispatchEvent(me('pointerdown', x, y)); e.dispatchEvent(me('pointerup', x, y)); };
  window.__sd = {
    rect,
    apply(c) {
      if (c.tool) $('tools').querySelector('[data-tool="' + c.tool + '"]').click();
      if (c.tip != null) $('tips').querySelector('[data-tip="' + c.tip + '"]').click();
      if (c.h != null) {
        const w = rect('wheel'), R = w.w / 2, a = (c.h - .5) * 2 * Math.PI;
        press('wheel', w.x + R + Math.cos(a) * c.s * R * .995, w.y + R + Math.sin(a) * c.s * R * .995);
      }
      const sl = (id, f) => { const r = rect(id); press(id, r.x + r.w / 2, r.y + Math.min(.999, Math.max(0, f)) * r.h); };
      if (c.bf != null) sl('bs', c.bf);
      if (c.size != null) sl('szS', c.size);
      if (c.op != null) sl('os', c.op);
      return getComputedStyle($('app')).getPropertyValue('--col').trim();
    },
    info() {
      const cs = getComputedStyle($('app'));
      return {col: cs.getPropertyValue('--col').trim(), sw: $('szS').offsetWidth, st: $('stage').offsetWidth,
              stab: $('stabB').textContent, word: $('gWord').textContent, theme: $('gTheme').textContent,
              player: $('pTag').textContent, timer: $('timer').textContent,
              stageBg: getComputedStyle($('stage')).backgroundColor};
    },
    canvas() { return $('draw').toDataURL('image/png'); },
    async run(strokes, msList, dwell) {
      const s = $('stroke'), r = s.getBoundingClientRect(), k = r.width / %(W)d;
      for (let i = 0; i < strokes.length; i++) {
        const pts = strokes[i], ms = msList[i], t0 = performance.now();
        const X = q => r.left + q[0] * k, Y = q => r.top + q[1] * (r.height / %(W)d);
        s.dispatchEvent(pe('pointerdown', X(pts[0]), Y(pts[0]), pts[0][2]));
        const n = pts.length, per = Math.max(ms / Math.max(1, n - 1), dwell || 0);
        for (let j = 1; j < n; j++) {
          s.dispatchEvent(pe('pointermove', X(pts[j]), Y(pts[j]), pts[j][2]));
          if (per >= 6) { const due = t0 + j * per; const w = due - performance.now(); if (w > 1) await sleep(w); }
        }
        s.dispatchEvent(pe('pointerup', X(pts[n - 1]), Y(pts[n - 1]), 0));
        if (per < 6) { const rest = ms - (performance.now() - t0); if (rest > 2) await sleep(rest); }
      }
      return true;
    },
    tap(x, y) {
      const s = $('stroke'), r = s.getBoundingClientRect(), k = r.width / %(W)d;
      s.dispatchEvent(pe('pointerdown', r.left + x * k, r.top + y * k, .8));
      s.dispatchEvent(pe('pointerup', r.left + x * k, r.top + y * k, 0));
    }
  };
})();
""" % {"W": CANVAS}


def rgb2hsv(r, g, b):
    r, g, b = r / 255, g / 255, b / 255
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    h = 0.0
    if d:
        if mx == r:
            h = ((g - b) / d) % 6
        elif mx == g:
            h = (b - r) / d + 2
        else:
            h = (r - g) / d + 4
    return (h / 6) % 1, (d / mx if mx else 0), mx


class SpeedDraw:
    def __init__(self, url: str, headless: bool = True, viewport=(1540, 1190), slow_mo: int = 0):
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        self.browser = self._pw.chromium.launch(headless=headless, slow_mo=slow_mo)
        self.page = self.browser.new_page(viewport={"width": viewport[0], "height": viewport[1]})
        self.errors: List[str] = []
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.goto(url)
        self.page.wait_for_selector("#startBtn")
        self.page.evaluate(JS)
        self.state: Dict = {}
        self.cur: Dict = {}
        self.color_err: List[int] = []

    def close(self):
        try:
            self.browser.close()
        finally:
            self._pw.stop()

    __enter__ = lambda self: self
    __exit__ = lambda self, *a: self.close()

    # ---------- setup & alur game ----------
    def setup(self, players: List[str], time_s: int = 60, theme: Optional[str] = None):
        p = self.page
        while p.locator("#plist .prow").count() < len(players):
            p.click("#addP")
        while p.locator("#plist .prow").count() > len(players):
            p.locator("#plist .prow button").last.click()
        for i, n in enumerate(players):
            p.locator("#plist .prow input").nth(i).fill(n)
        label = {60: "1 menit", 300: "5 menit", 600: "10 menit", 0: "Tanpa batas"}.get(time_s)
        if label:
            p.locator("#timeChips .chip", has_text=label).first.click()
        if theme:
            p.locator("#themeChips .chip", has_text=theme).first.click()

    def start(self):
        self.page.click("#startBtn")

    def wait_ready(self, timeout=30) -> Optional[str]:
        """Tunggu layar 'Giliran' (atau hasil akhir). Kembalikan nama pemain, atau None bila game selesai."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.page.evaluate("document.getElementById('result').classList.contains('on')"):
                return None
            if self.page.evaluate("document.getElementById('pass').classList.contains('on')") and \
                    self.page.evaluate("!document.getElementById('readyBtn').disabled"):
                return self.page.inner_text("#passName").strip()
            time.sleep(.1)
        return None

    def begin_turn(self) -> Dict:
        self.page.click("#readyBtn")
        self.page.wait_for_function("document.getElementById('game').classList.contains('on')")
        self.page.wait_for_timeout(150)
        self.cur = {}
        info = self.info()
        m = re.match(r"(\d+)\s*:\s*(\d+)\s*:\s*(\d+)", info["timer"])
        limit = int(m.group(1)) * 60 + int(m.group(2)) if m else 0
        # stabilizer 0 supaya garis persis mengikuti titik
        for _ in range(4):
            if self.info()["stab"].strip().endswith("0"):
                break
            self.page.click("#stabB")
        return dict(word=info["word"], theme=info["theme"], player=info["player"], limit=limit, t_start=time.time())

    def info(self) -> Dict:
        return self.page.evaluate("window.__sd.info()")

    def submit(self):
        self.page.click("#submit")

    def playing(self) -> bool:
        return self.page.evaluate("document.getElementById('game').classList.contains('on')")

    # ---------- kontrol UI ----------
    def rect(self, id) -> Dict:
        return self.page.evaluate("id => window.__sd.rect(id)", id)

    def _press(self, x, y):
        self.page.mouse.move(x, y)
        self.page.mouse.down()
        self.page.mouse.up()

    def _slider(self, id, f):
        r = self.rect(id)
        f = min(.999, max(0.0, f))
        self._press(r["x"] + r["w"] / 2, r["y"] + f * r["h"])

    def set_color(self, rgb):
        h, s, v = rgb2hsv(*rgb)
        bf = .5 if v >= .999 else .5 + .5 * (1 - v)
        w = self.rect("wheel")
        R = w["w"] / 2
        ang = (h - .5) * 2 * math.pi
        self._press(w["x"] + R + math.cos(ang) * s * R * .995, w["y"] + R + math.sin(ang) * s * R * .995)
        self._slider("bs", bf)

    def set_opacity(self, op):
        self._slider("os", op)

    def set_size(self, tool, radius):
        info = self.info()
        rm = TOOL_RM[tool]
        full = info["sw"] / max(1, info["st"]) * CANVAS          # diameter dasar maksimum
        f = (2 * radius / rm) / full
        self._slider("szS", f)

    def apply_set(self, o: Dict):
        cur = self.cur
        c: Dict = {}
        if cur.get("tool") != o["tool"]:
            c["tool"] = cur["tool"] = o["tool"]
        if o["tool"] != "bucket" and cur.get("tip") != o["tip"]:
            c["tip"] = cur["tip"] = o["tip"]
        if o.get("rgb") is not None and cur.get("rgb") != tuple(o["rgb"]):
            h, s_, v = rgb2hsv(*o["rgb"])
            c.update(h=h, s=s_, bf=.5 if v >= .999 else .5 + .5 * (1 - v))
            cur["rgb"] = tuple(o["rgb"])
            c["_want"] = list(o["rgb"])
        if o.get("radius") is not None and (cur.get("radius"), cur.get("rtool")) != (o["radius"], o["tool"]):
            if "geom" not in cur or cur.get("geom_t") != id(self.cur):
                info = self.info()
                cur["geom"] = info["sw"] / max(1, info["st"]) * CANVAS
            c["size"] = (2 * o["radius"] / TOOL_RM[o["tool"]]) / cur["geom"]
            cur["radius"], cur["rtool"] = o["radius"], o["tool"]
        if cur.get("opacity") != o["opacity"]:
            c["op"] = o["opacity"]
            cur["opacity"] = o["opacity"]
        want = c.pop("_want", None)
        if c:
            got = self.page.evaluate("c => window.__sd.apply(c)", c)
            if want is not None:
                m = re.findall(r"\d+", got)
                if len(m) >= 3:
                    err = max(abs(int(m[i]) - want[i]) for i in range(3))
                    self.color_err.append(err)

    # ---------- membaca kanvas ----------
    def read_canvas(self):
        """Kembalikan (rgb, alpha) kanvas gambar saat ini, dikomposit di atas warna latar game."""
        url = self.page.evaluate("window.__sd.canvas()")
        im = Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGBA")
        a = np.array(im)
        bgs = self.info()["stageBg"]
        m = re.findall(r"\d+", bgs)
        bg = np.array([int(x) for x in m[:3]], np.float32) if len(m) >= 3 else np.array([217, 217, 217], np.float32)
        al = a[..., 3:4].astype(np.float32) / 255
        rgb = a[..., :3] * al + bg * (1 - al)
        return rgb.astype(np.uint8), a[..., 3]

    # ---------- menjalankan rencana ----------
    def run_ops(self, ops: List[Dict], seconds: float, on_progress=None, min_ms: float = 3.0):
        """Jalankan ops; goresan disebar sehingga seluruhnya selesai dalam 'seconds' detik waktu nyata
        (tempo disesuaikan terus-menerus terhadap jam dinding)."""
        from .planner import op_cost
        costs = [op_cost(o) * o.get("sc", 1.0) if o["op"] == "stroke" else 0.0 for o in ops]
        suffix = np.concatenate([np.cumsum(costs[::-1])[::-1], [0.0]])
        n_ui_after = np.concatenate([np.cumsum([1 if o["op"] in ("set", "fill", "bg") else 0 for o in ops][::-1])[::-1], [0]])
        t_start = time.time()
        buf = []            # (pts, cost, slow, index)
        slow_flag = False

        def flush(next_i):
            nonlocal buf
            if not buf:
                return
            left = seconds - (time.time() - t_start) - n_ui_after[next_i] * .03
            rest = sum(b[1] for b in buf) + suffix[next_i]
            pace = max(0.0, left) / max(rest, 1e-6)
            self.page.evaluate("([s,m,d]) => window.__sd.run(s,m,d)",
                               [[b[0] for b in buf], [max(min_ms, b[1] * pace * 1000) for b in buf], 34 if buf[0][2] else 0])
            buf = []

        for i, o in enumerate(ops):
            k = o["op"]
            if k == "set":
                flush(i)
                self.apply_set(o)
            elif k == "stroke":
                sl = bool(o.get("slow"))
                if buf and sl != buf[0][2]:
                    flush(i)
                buf.append((o["pts"], costs[i], sl))
                if len(buf) >= 16:
                    flush(i + 1)
            elif k == "bg":
                flush(i)
                self.page.evaluate("document.getElementById('bgsw').click()")
            elif k == "fill":
                flush(i)
                before = self.read_canvas()[1]
                self.page.evaluate("([x,y]) => window.__sd.tap(x,y)", [o["x"], o["y"]])
                self.page.wait_for_timeout(60)
                after = self.read_canvas()[1]
                added = int(((after > 10) & ~(before > 10)).sum())
                if o.get("guard") and added > 1.35 * o["guard"]["area"]:      # ember bocor keluar gambar -> batalkan
                    self.page.evaluate("document.getElementById('undo').click()")
            if on_progress and i % 25 == 0:
                on_progress(i, len(ops))
        flush(len(ops))
