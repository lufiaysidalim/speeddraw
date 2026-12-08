"""Perencana gambar: mengubah gambar acuan menjadi daftar perintah (ganti tool/warna, goresan, ember, dst).

Strategi "pelukis rakus" (coarse-to-fine): planner menyimpan kanvas simulasi `sim`. Tiap lapis hanya mengecat
piksel yang warnanya masih berbeda dari acuan, jadi lapis kasar menutup bidang besar, lapis halus menutup tepi
dan detail, lapis transparan membuat gradasi bayangan/cahaya, lalu garis tepi, blur, penghapus, dan sorotan.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import cv2
import numpy as np
from scipy import ndimage as ndi

from .analyse import Analysis, CANVAS, F, G, contours_canvas, delta_e, quantize, rgb2lab
from .levels import Layer, Level, TOOL_PMIN, TOOL_RM, get_level


def clip_rgb(c):
    return tuple(int(max(0, min(255, round(v)))) for v in c)


def dkv(c, k, m):
    return tuple(max(0, min(int(round(v * k)), int(v) - m)) for v in c[:3])


def darker(c, k):
    return clip_rgb([v * k for v in c])


def lighter(c, k):
    return clip_rgb([v + (255 - v) * k for v in c])


def hsv_shift(c, dh, ds=1.0, dv=1.0):
    h, s, v = cv2.cvtColor(np.uint8([[list(c)]]), cv2.COLOR_RGB2HSV)[0, 0].astype(float)
    h = (h + dh * 180) % 180
    out = cv2.cvtColor(np.uint8([[[h, min(255, s * ds), min(255, v * dv)]]]), cv2.COLOR_HSV2RGB)[0, 0]
    return tuple(int(x) for x in out)


@dataclass
class Plan:
    ops: List[dict]
    level: str
    natural_s: float
    cost_s: float = 0.0
    meta: Dict = field(default_factory=dict)

    def stroke_count(self):
        return sum(1 for o in self.ops if o["op"] == "stroke")

    def tools_used(self):
        return sorted({o["tool"] for o in self.ops if o["op"] == "set"})

    def colors_used(self):
        return len({tuple(o["rgb"]) for o in self.ops if o["op"] == "set" and o.get("rgb") is not None})


# ---------- biaya (perkiraan detik) ----------
def op_cost(o):
    k = o["op"]
    if k == "stroke":
        return .012 + o["length"] * .00045 * (6 if o.get("slow") else 1)
    if k == "set":
        return .05
    if k == "fill":
        return .08
    return .03


def total_cost(ops):
    return sum(op_cost(o) for o in ops)


# ---------- util goresan ----------
def resample(points, spacing):
    p = np.asarray(points, np.float32)
    if len(p) < 2:
        return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(cum[-1] / spacing) + 1)
    t = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(t, cum, p[:, 0]), np.interp(t, cum, p[:, 1])], 1)


def path_len(p):
    return float(np.linalg.norm(np.diff(np.asarray(p, np.float32), axis=0), axis=1).sum()) if len(p) > 1 else 0.0


class Planner:
    def __init__(self, level: Level, a: Analysis, seed: int = 0, coarse: float = 1.0, budget_s: Optional[float] = None):
        # warna selalu sama dengan acuan (tanpa warna meleset / ember latar acak), di semua level
        level = Level(**{**level.__dict__, "color_error": 0.0, "bucket_first": False})
        self.lv, self.a, self.coarse = level, a, coarse
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.budget = budget_s
        self.ops: List[dict] = []
        self.cur = {}
        self.target = a.rgb.astype(np.float32)
        self.target_lab = a.lab
        self.sim = np.full((G, G, 3), 217, np.float32)     # warna latar game
        self.sim_lab = rgb2lab(self.sim.astype(np.uint8))
        self.mask = a.mask
        # kesalahan global (pemula): geser/skala/rotasi
        j = level.jitter
        self.sx = 1 + self.rng.uniform(-.1, .05) * (j > 0)
        self.rot = self.rng.uniform(-.1, .1) * (j > 0)
        self.tx, self.ty = (self.rng.uniform(-j, j), self.rng.uniform(-j, j)) if j else (0, 0)

    # --- koordinat ---
    def to_canvas(self, pts_grid=None, pts_canvas=None):
        if pts_canvas is None:
            p = np.asarray(pts_grid, np.float32)[:, :2] * F + F / 2
        else:
            p = np.asarray(pts_canvas, np.float32)[:, :2].copy()
        if False:  # gambar selalu lurus sesuai acuan (tanpa miring/geser)
            c = CANVAS / 2
            x, y = p[:, 0] - c, p[:, 1] - c
            cr, sr = np.cos(self.rot), np.sin(self.rot)
            p = np.stack([(x * cr - y * sr) * self.sx + c + self.tx, (x * sr + y * cr) * self.sx + c + self.ty], 1)
        return np.clip(p, 0, CANVAS - 1)

    # --- perintah dasar ---
    def set(self, tool, tip=0, rgb=None, radius=None, opacity=1.0, pri=0):
        st = dict(op="set", tool=tool, tip=int(tip), rgb=None if rgb is None else tuple(int(v) for v in rgb),
                  radius=None if radius is None else float(radius), opacity=float(opacity), pri=pri)
        key = (st["tool"], st["tip"], st["rgb"], st["radius"], st["opacity"])
        if self.cur.get("key") == key:
            return
        self.cur["key"] = key
        self.ops.append(st)

    def stroke(self, pts_canvas, tool, pri=0, pressure=None, taper=False, wobble=0.0, slow=False, jitter=True):
        p = np.asarray(pts_canvas, np.float32)[:, :2]
        if len(p) < 2:
            p = np.vstack([p, p + .6])
        if jitter:
            p = self.to_canvas(pts_canvas=p)
        n = len(p)
        pm = TOOL_PMIN.get(tool, .6)
        if pressure is not None:
            pr = np.asarray(pressure, np.float32)
        elif taper and n > 2:
            t = np.linspace(0, 1, n)
            pr = pm + (1 - pm) * np.sin(np.pi * t) ** .55
        else:
            pr = np.full(n, .9, np.float32)
        wob = wobble or self.lv.wobble
        if wob > 0 and n > 2:
            d = np.gradient(p, axis=0)
            nr = np.stack([-d[:, 1], d[:, 0]], 1)
            nr /= (np.linalg.norm(nr, axis=1, keepdims=True) + 1e-6)
            ph = self.rng.uniform(0, 6.28)
            off = (np.sin(np.arange(n) * .55 + ph) + .5 * np.sin(np.arange(n) * 1.3 + ph * 2)) * wob * .5
            p = p + nr * off[:, None]
        p = np.clip(p, 0, CANVAS - 1)
        self.ops.append(dict(op="stroke", tool=tool, pts=np.round(np.c_[p, pr], 2).tolist(), length=path_len(p),
                             pri=pri, slow=slow))

    # --- simulasi kanvas ---
    def paint_sim(self, strokes_grid, radius_canvas, rgb, opacity):
        m = np.zeros((G, G), np.uint8)
        th = max(1, int(round(2 * radius_canvas / F)))
        for s in strokes_grid:
            cv2.polylines(m, [np.round(np.asarray(s, np.float32)).astype(np.int32).reshape(-1, 1, 2)], False, 1, th, cv2.LINE_8)
        mm = m.astype(bool)
        col = np.array(rgb, np.float32)
        self.sim[mm] = self.sim[mm] * (1 - opacity) + col * opacity
        self.sim_lab = rgb2lab(np.clip(self.sim, 0, 255).astype(np.uint8))
        return mm

    # --- arsir (hatch) ---
    def hatch(self, path_mask, radius_canvas, overlap, angle_deg, gap=0.0):
        """Garis-garis sejajar yang dipotong tepat pada path_mask. Mengembalikan list polyline (koordinat grid)."""
        h, w = path_mask.shape
        spacing = max(1.0, radius_canvas * overlap / F)
        sz = int(np.ceil(np.hypot(h, w))) + 2
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
        M[0, 2] += (sz - w) / 2
        M[1, 2] += (sz - h) / 2
        big = cv2.warpAffine(path_mask.astype(np.uint8), M, (sz, sz), flags=cv2.INTER_NEAREST)
        Minv = cv2.invertAffineTransform(M)
        rows = np.where(big.any(1))[0]
        if not len(rows):
            return []
        out, k = [], 0
        y = rows.min() + spacing / 2
        while y <= rows.max():
            row = big[int(round(y))]
            d = np.diff(np.concatenate([[0], row, [0]]))
            st, en = np.where(d == 1)[0], np.where(d == -1)[0] - 1
            runs = [(s, e) for s, e in zip(st, en) if e - s >= 1]
            if k % 2:
                runs = runs[::-1]
            for s, e in runs:
                if self.rng.random() < gap:
                    continue
                a, b = (s, e) if k % 2 == 0 else (e, s)
                pts = np.array([[a, y], [(a + b) / 2, y], [b, y]], np.float32)
                orig = (Minv[:, :2] @ pts.T).T + Minv[:, 2]
                out.append(orig)
            y += spacing
            k += 1
        return out

    def principal_angle(self, m):
        ys, xs = np.nonzero(m)
        if len(xs) < 5:
            return 0.0
        c = np.cov(np.stack([xs, ys]))
        w, v = np.linalg.eigh(c)
        ax = v[:, 1]
        return float(np.degrees(np.arctan2(ax[1], ax[0])))

    # --- lapisan cat ---
    def paint_layers(self, layers=None):
        lv = self.lv
        qb = getattr(self, "qb", None) or quantize(self.a, lv.k_base, self.seed)
        qd = getattr(self, "qd", None) or (quantize(self.a, lv.k_detail, self.seed + 1) if lv.k_detail else qb)
        self.qb, self.qd = qb, qd
        pals = {"base": qb.palette.copy(), "detail": qd.palette.copy()}
        if lv.color_error:
            for key in pals:
                for i in range(len(pals[key])):
                    if self.rng.random() < lv.color_error:
                        pals[key][i] = hsv_shift(tuple(pals[key][i]), self.rng.choice([-1, 1]) * self.rng.uniform(.06, .22))
        labs = {"base": qb.labels, "detail": qd.labels}
        for li, L in enumerate(layers or lv.layers):
            R = L.radius * (self.coarse if L.priority == 0 and L.radius > 8 else 1.0)
            rg = R / F
            labels, pal = labs[L.palette], pals[L.palette]
            thr = L.min_delta or 10.0
            de = delta_e(self.target_lab, self.sim_lab)
            cand = self.mask & (de > thr)
            if L.where in ("dark", "light"):
                dl = self.target_lab[..., 0] - self.sim_lab[..., 0]
                cand &= (dl < -5) if L.where == "dark" else (dl > 5)
                cand = ndi.binary_opening(cand, iterations=1)
            if not cand.any():
                continue
            order = np.argsort(-np.array([(cand & (labels == l)).sum() for l in range(len(pal))]))
            base_angle = self.rng.uniform(0, 180) if lv.jitter else (35 + li * 25)
            for l in order:
                cm = cand & (labels == l)
                if cm.sum() < (6 if L.priority else 12):
                    continue
                # posisi garis: tengah bidang (jauh dari tepi label) supaya tidak melewati batas warna lain
                region = labels == l
                er = max(0.0, .75 * rg) if L.radius > 5 else 0.0
                allowed = region
                if er >= 1:
                    allowed = ndi.binary_erosion(region, structure=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * er) + 1,) * 2))
                    # bagian tipis yang tak terjangkau tetap dilayani lapis halus
                path_mask = allowed & ndi.binary_dilation(cm, iterations=max(1, int(rg * .8)))
                if path_mask.sum() < 4:
                    continue
                ang = self.principal_angle(cm) if L.where == "all" and L.radius > 8 else base_angle + self.rng.uniform(-20, 20)
                strokes = self.hatch(path_mask, R, L.overlap, ang, lv.gap)
                if not strokes:
                    continue
                # warna (dikompensasi untuk lapis transparan)
                c = np.array(pal[l], np.float32)
                if L.opacity < .98:
                    sim_mean = self.sim[cm].mean(0)
                    c = sim_mean + (c - sim_mean) / L.opacity
                    if L.where == "dark":
                        c = np.minimum(c, np.array(pal[l], np.float32))
                    if L.where == "light":
                        c = np.maximum(c, np.array(pal[l], np.float32))
                rgb = clip_rgb(c)
                tip = int(self.rng.choice(L.tips))
                self.set(L.tool, tip, rgb, R, L.opacity, L.priority)
                wob = lv.wobble * (R > 10)
                for s in strokes:
                    sc = self.to_canvas(pts_grid=s)
                    ln = path_len(sc)
                    pts = resample(sc, 14) if ln > 14 else sc
                    self.stroke(pts, L.tool, pri=L.priority, taper=True, wobble=wob, jitter=False)
                self.paint_sim([np.asarray(s) for s in strokes], R * 1.0, rgb if L.opacity >= .98 else np.array(pal[l]), L.opacity)

    # --- latar & bayangan ---
    def background(self):
        lv = self.lv
        if lv.background == "none":
            return None
        dom = tuple(self.qb.palette[0])
        bgc = lighter(hsv_shift(dom, .5, .6), .72)
        self.ops.append(dict(op="set", tool="pencil", tip=0, rgb=bgc, radius=2.0, opacity=1.0, pri=0))
        self.cur = {}
        self.ops.append(dict(op="bg", pri=0))
        self.sim[:] = np.array(bgc, np.float32)
        self.sim_lab = rgb2lab(self.sim.astype(np.uint8))
        x0, y0, x1, y1 = self.a.bbox
        cx, cy = (x0 + x1) / 2 * F, (y0 + y1) / 2 * F
        if lv.background == "scene":     # cahaya lembut di belakang objek
            halo = lighter(bgc, .6)
            self.set("brush", 4, halo, 70, .45, 2)
            for r in (0, 35, 70):
                a = np.linspace(0, 2 * np.pi, 9)
                pts = np.c_[cx + (r * .6 + 40) * np.cos(a + r), cy + (r * .5 + 30) * np.sin(a + r)]
                self.stroke(pts, "brush", pri=2, jitter=False)
        if lv.ground_shadow:
            gw = (x1 - x0) * F
            sh = darker(bgc, .55)
            self.set("brush", 4, sh, max(10, gw * .13), .5, 1)
            gy = (y1 + 1.5) * F
            self.stroke([[cx - gw * .3, gy], [cx, gy + 2], [cx + gw * .3, gy]], "brush", pri=1, jitter=False)
        return bgc

    # --- garis tepi ---
    def outline(self, final=True):
        lv = self.lv
        if not lv.outline:
            return
        dom = tuple(self.qb.palette[0])
        oc = darker(dom, .28)
        self.set(lv.outline_tool, 0, oc, lv.outline_radius, 1.0, 0)
        for q, nr in contours_canvas(self.mask, 2.0, 3.2):
            n = len(q)
            chunk = 46
            order = list(range(0, n, chunk - 2))
            for s0 in order:
                if lv.outline == "partial" and self.rng.random() < .3:
                    continue
                idx = [(s0 + i) % n for i in range(chunk + 1)]
                pts = q[idx]
                if lv.outline_pressure:
                    d = nr[idx] @ np.array([.6, .8])        # sisi kena bayangan (kanan-bawah) lebih tebal
                    pr = .35 + .65 * (.5 + .5 * d)
                    pr = ndi.gaussian_filter1d(pr, 2)
                else:
                    pr = None
                self.stroke(pts, lv.outline_tool, pri=0, pressure=pr, wobble=lv.wobble * .6, jitter=bool(lv.jitter))
        if lv.outline == "full+inner":
            self.inner_lines(oc)

    def inner_lines(self, oc):
        """Garis halus pada batas antarbidang warna yang kontrasnya jelas."""
        lv = self.lv
        qd = self.qd if lv.k_detail else self.qb
        lab = qd.labels
        edge = np.zeros(lab.shape, np.uint8)
        for dx, dy in ((1, 0), (0, 1)):
            a = lab[: G - dy, : G - dx]
            b = lab[dy:, dx:]
            ok = (a >= 0) & (b >= 0) & (a != b)
            pa = qd.lab_pal[np.clip(a, 0, None)]
            pb = qd.lab_pal[np.clip(b, 0, None)]
            strong = ok & (delta_e(pa, pb) > (22 if lv.name == "jenius" else 30))
            edge[: G - dy, : G - dx][strong] = 1
        inner = ndi.binary_erosion(self.mask, iterations=2)
        edge = (edge.astype(bool) & inner).astype(np.uint8)
        edge = cv2.dilate(edge, np.ones((2, 2), np.uint8))
        cs, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        lines = []
        for c in cs:
            p = c[:, 0, :].astype(np.float32)
            p = p[: len(p) // 2 + 1] if len(p) > 6 else p
            if len(p) < 9:
                continue
            lines.append(p)
        lines.sort(key=lambda p: -len(p))
        self.set("pencil", 0, darker(oc, 1.3), 1.6, 1.0, 2)
        for p in lines[: (14 if lv.name == "hebat" else 40)]:
            sm = np.stack([ndi.gaussian_filter1d(p[:, 0], 1.2, mode="nearest"), ndi.gaussian_filter1d(p[:, 1], 1.2, mode="nearest")], 1)
            self.stroke(resample(sm * F + F / 2, 5), "pencil", pri=2, taper=True, wobble=0, jitter=False)

    # --- sponge blur ---
    def blur_pass(self):
        lv = self.lv
        if not lv.blur:
            return
        lab = self.qb.labels
        gy, gx = np.gradient(cv2.GaussianBlur(self.target_lab[..., 0], (0, 0), 1.5))
        edge = np.zeros(lab.shape, bool)
        edge[:, :-1] |= (lab[:, :-1] != lab[:, 1:]) & (lab[:, :-1] >= 0) & (lab[:, 1:] >= 0)
        edge[:-1, :] |= (lab[:-1, :] != lab[1:, :]) & (lab[:-1, :] >= 0) & (lab[1:, :] >= 0)
        edge &= ndi.binary_erosion(self.mask, iterations=3)
        ys, xs = np.nonzero(edge)
        if not len(xs):
            return
        sel = self.rng.choice(len(xs), min(lv.blur, len(xs)), replace=False)
        self.set("blur", 0, None, 9 if lv.blur < 25 else 8, .85, 2)
        for i in sel:
            x, y = xs[i], ys[i]
            gxv, gyv = gx[y, x], gy[y, x]
            mg = np.hypot(gxv, gyv)
            nx, ny = (gxv / mg, gyv / mg) if mg > 1e-3 else (1, 0)
            c = np.array([x, y], np.float32) * F + F / 2
            d = np.array([nx, ny]) * 9
            self.stroke(np.array([c - d, c, c + d]), "blur", pri=2, wobble=0, jitter=False)

    # --- penghapus: rapikan cat yang keluar garis ---
    def tidy(self):
        lv = self.lv
        if not lv.eraser_tidy:
            return
        Re = 5.0 if lv.name != "biasa" else 6.0
        self.set("eraser", 0, None, Re, 1.0, 1)
        for q, nr in contours_canvas(self.mask, 2.0, 3.0):
            p = q + nr * (Re + 1.2)
            n = len(p)
            for s0 in range(0, n, 58):
                seg = p[s0: s0 + 60]
                if len(seg) > 2:
                    self.stroke(seg, "eraser", pri=1, wobble=0, jitter=False, pressure=np.full(len(seg), .9))

    # --- cahaya ---
    def lights(self):
        lv = self.lv
        if lv.highlights == "none":
            return
        L = self.target_lab[..., 0]
        d = ndi.distance_transform_edt(self.mask)
        thr = np.percentile(L[self.mask & (d > 2)], 93) if (self.mask & (d > 2)).any() else 90
        hm = self.mask & (d > 2) & (L >= thr)
        comp, n = ndi.label(hm)
        spots = []
        for i in range(1, n + 1):
            ys, xs = np.nonzero(comp == i)
            if len(xs) >= 6:
                spots.append((len(xs), xs.mean(), ys.mean()))
        spots.sort(reverse=True)
        spots = spots[:6]
        if not spots:
            return
        if lv.highlights == "glow":
            self.set("eraser", 4, None, 9, .35, 2)           # angkat warna jadi lebih terang
            for _, x, y in spots[:2]:
                c = np.array([x, y]) * F + F / 2
                self.stroke([c - [3, 2], c + [3, 2]], "eraser", pri=2, jitter=False)
            self.set("brush", 4, (255, 255, 255), 9, .75, 2)
            for _, x, y in spots:
                c = np.array([x, y]) * F + F / 2
                self.stroke([c - [4, 2], c + [4, 2]], "brush", pri=2, jitter=False)
            if lv.spray:
                self.set("spray", 1, (255, 255, 255), 8, .6, 2)
                for _, x, y in spots[:4]:
                    c = np.array([x, y]) * F + F / 2
                    self.stroke([c + [-6, 4], c + [6, -4]], "spray", pri=2, slow=True, jitter=False)
        else:
            self.set("crayon", 1, (255, 255, 255), 5, .8, 2)
            for _, x, y in spots:
                c = np.array([x, y]) * F + F / 2
                self.stroke([c - [3, 1.5], c + [3, 1.5]], "crayon", pri=2, jitter=False)

    def mistake(self):
        if not self.lv.mistake:
            return
        x0, y0, x1, y1 = self.a.bbox
        cx, cy = (x0 + x1) * F / 2, (y0 + y1) * F / 2
        r = (x1 - x0) * F * .25
        self.set("eraser", 0, None, 10, 1.0, 1)
        self.stroke([[cx - r, cy - r * .3], [cx + r, cy + r * .3]], "eraser", pri=1, wobble=2, jitter=False)

    # --- bucket badan utama ---
    def bucket_body(self):
        lv = self.lv
        if not lv.bucket_body:
            return False
        # garis tepi tertutup dulu (tipis), lalu ember pada warna dominan
        dom = tuple(self.qb.palette[0])
        saved = (lv.outline,)
        self.set(lv.outline_tool, 0, darker(dom, .3), lv.outline_radius + .6, 1.0, 0)
        for q, nr in contours_canvas(self.mask, 2.0, 2.6):
            qq = np.vstack([q, q[:3]])
            self.stroke(qq, lv.outline_tool, pri=0, wobble=0, jitter=False, pressure=np.full(len(qq), .95))
        # titik semai: sel di dalam badan yang paling jauh dari tepi dan berlabel dominan
        d = ndi.distance_transform_edt(self.mask & (self.qb.labels == 0))
        y, x = np.unravel_index(np.argmax(d), d.shape)
        self.set("bucket", 1, dom, 2, 1.0, 0)
        self.ops.append(dict(op="fill", x=float(x * F + F / 2), y=float(y * F + F / 2), pri=0,
                             guard=dict(area=float((self.mask).sum() * F * F))))
        # simulasikan hasil ember
        body = self.mask & (self.qb.labels >= 0)
        inner = ndi.binary_erosion(body, iterations=1)
        self.sim[inner] = np.array(dom, np.float32)
        self.sim_lab = rgb2lab(np.clip(self.sim, 0, 255).astype(np.uint8))
        return True


    # =====================================================================================
    # Resep bertahap (sama dengan AI di dalam game):
    # 1 bayangan crayon abu gelap (tengah solid, tepi 0%, datar di kanan-bawah) -> 2 kuas solid warna dasar dengan
    # gradasi (kiri-atas +20% terang, kanan-bawah -30% gelap) -> 3 blur (60% badan, 80% tepi, 50% bayangan)
    # -> 4 spidol solid mengikuti bentuk benda (warna benda, bukan hitam) -> 5 pensil solid detail + cahaya putih
    # kiri-atas + bayangan gelap kanan-bawah -> 6 ember latar.
    # =====================================================================================
    def staged(self):
        self.marks = []
        lv, S, a = self.lv, self.lv.stg, self.a
        x0, y0, x1, y1 = a.bbox
        wG, hG = x1 - x0 + 1, y1 - y0 + 1
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        Wpx = max(wG, hG) * F
        nb = int(S["bands"])
        # ukuran alat: Cupu 400%, Biasa 300%, Hebat 200%, Jenius 100% x faktor waktu (1 mnt 200%, 5 mnt 100%, 10 mnt 50%, tanpa batas 35%)
        tsec = (self.budget / .93) if self.budget else 1e9
        if tsec >= 1e9:
            tm = .35
        elif tsec <= 60:
            tm = 2.0
        elif tsec <= 300:
            tm = float(np.exp(np.log(2) * (1 - np.log(tsec / 60) / np.log(5))))
        elif tsec <= 600:
            tm = float(np.exp(np.log(.5) * np.log(tsec / 300) / np.log(2)))
        else:
            tm = max(.3, .5 * (600 / tsec) ** .5)
        RM = {"cupu": 4, "biasa": 3, "hebat": 2, "jenius": 1}.get(lv.name, 1) * tm
        RS = min(RM, 2.2)
        cap_r = max(22.0, min(70.0, 22 * RM))
        mn_k = max(.5, min(1.0, RM))
        yy, xx = np.mgrid[:G, :G]
        u = np.clip(((xx - cx) / (wG / 2) + (yy - cy) / (hG / 2)) / 2, -1, 1)
        band = np.round((u + 1) / 2 * (nb - 1)).astype(int) if nb > 1 else np.zeros((G, G), int)

        def adj(c, b):
            """gradasi: kiri-atas sampai 40% lebih terang, kanan-bawah sampai 50% lebih gelap."""
            ub = ((b / (nb - 1) * 2 - 1) if nb > 1 else 0) * S["grad"]
            return lighter(c, .4 * -ub) if ub < 0 else darker(c, 1 - .5 * ub)

        def edge_col(c, k):
            l = .3 * c[0] + .59 * c[1] + .11 * c[2]
            return darker(c, k - .28 * min(1, max(0, (l - 110) / 140)))

        def bd(w):
            """tebal dasar (diameter px) mengikuti lebar bagian: pena 100%, spidol 180%, kuas 250%."""
            return float(np.clip(w * .06, 2.4, 14)) * RM

        ubm = (band / (nb - 1) * 2 - 1 if nb > 1 else np.zeros((G, G))) * S["grad"]
        t = a.rgb.astype(np.float32)
        lt = np.clip(-ubm, 0, 1)[..., None] * .4
        dk = 1 - np.clip(ubm, 0, 1)[..., None] * .5
        self.target_adj = np.clip((t + (255 - t) * lt) * dk, 0, 255)
        qb, qd = self.qb, self.qd
        palb = qb.palette.copy()
        for i in range(len(palb)):
            if lv.color_error and self.rng.random() < lv.color_error:
                palb[i] = hsv_shift(tuple(palb[i]), self.rng.choice([-1, 1]) * self.rng.uniform(.06, .22))
        dist = ndi.distance_transform_edt(self.mask)
        tot = int(self.mask.sum())
        shR = max(7.0, Wpx * .05) * RS
        Rglow = max(2.0, Wpx * .012) * RS

        def cell(pt):
            return int(np.clip(pt[1] / F, 0, G - 1)), int(np.clip(pt[0] / F, 0, G - 1))

        def label_at(K, pt):
            r, c = cell(pt)
            l = K.labels[r, c]
            if l >= 0:
                return int(l)
            win = K.labels[max(0, r - 2):r + 3, max(0, c - 2):c + 3]
            win = win[win >= 0]
            return int(np.bincount(win).argmax()) if len(win) else 0

        def parts_of(K, min_cells):
            """bagian benda = bidang berbentuk/berwarna berbeda: (label, mask, kontur-kanvas, lebar-px)."""
            res = []
            for l in range(len(K.palette)):
                lab, n = ndi.label(K.labels == l)
                for c in range(1, n + 1):
                    cm = lab == c
                    if cm.sum() < min_cells:
                        continue
                    w = 2 * float(ndi.distance_transform_edt(cm).max()) * F
                    cts = [q for q, nr in contours_canvas(cm, 2.0, 3.0)] if cm.sum() >= 8 else []
                    res.append((l, cm, cts, w))
            return res

        def runs_of(q, maxlen, min_d=2.4):
            out, run = [], []
            for pt in q:
                if dist[cell(pt)] > min_d:
                    run.append(pt)
                else:
                    if len(run) > 3:
                        out += [np.array(run[i:i + maxlen]) for i in range(0, len(run) - 1, maxlen - 1) if len(run[i:i + maxlen]) > 2]
                    run = []
            if len(run) > 3:
                out += [np.array(run[i:i + maxlen]) for i in range(0, len(run) - 1, maxlen - 1) if len(run[i:i + maxlen]) > 2]
            return out

        # 1) pemula: ember mengisi kertas; warna latar
        if lv.bucket_first:
            self.set("bucket", 0, lighter(hsv_shift(tuple(palb[min(1, len(palb) - 1)]), .3), .75), 2, 1.0, 0)
            self.ops.append(dict(op="fill", x=18.0, y=18.0, pri=0))
        self.background()
        self.marks.append((len(self.ops), 'sh'))
        # 3b) bayangan (setelah kuas dasar): crayon abu gelap, infill solid opacity 0%; oval datar kiri-kanan lancip di kanan-bawah
        shcx = min(G - 2, cx + wG * .12) * F
        shcy = min(G - 2, y1 + hG * .02) * F
        half = wG * .46 * F
        nrow = int(S.get("sh_rows", 5))
        rows = []
        for j in range(nrow):
            tt = (j / (nrow - 1)) * 2 - 1 if nrow > 1 else 0
            hw = half * (1 - abs(tt) ** 1.7)
            if hw < 3:
                continue
            yj = min(CANVAS - 2, shcy + tt * shR * .5 * (nrow - 1) / 2)
            rows.append(np.array([[max(1, shcx - hw), yj], [min(CANVAS - 2, shcx + hw), yj + self.rng.uniform(-1, 1)]]))
        soft = S["shadow"] == "soft"
        self.set("crayon", 4 if soft else 0, (46, 46, 52), shR, .03 if soft else .6, 0)
        for r in rows:
            self.stroke(r, "crayon", pri=0, wobble=lv.wobble * .4, jitter=False)
        if soft and S["detail"] > 0:
            # bayangan jatuh lebih kuat: lapis kedua lebih gelap, sempit, dekat objek
            self.set("crayon", 4, (30, 30, 36), shR * .75, .03, 0)
            for r in rows[:len(rows) - max(2, (len(rows) + 1) // 2)]:
                mx0 = (r[0][0] + r[1][0]) / 2
                hw0 = (r[1][0] - r[0][0]) / 2 * .72
                self.stroke(np.array([[mx0 - hw0, r[0][1] - .4 * F], [mx0 + hw0, r[1][1] - .4 * F]]), "crayon", pri=0,
                            wobble=lv.wobble * .3, jitter=False)
        self.marks.append((len(self.ops), 'br'))
        # 3) kuas (infill solid opacity 0%) warna dasar; ukuran 250% tebal dasar mengikuti lebar tiap bagian; gradasi
        btip = int(S.get("brush_tip", 4))
        bop = .03 if btip else 1.0
        angle = self.rng.uniform(0, 180) if lv.jitter else 40

        # latar (mis. kotak ikon): label tepi dominan yang menutupi >40% siluet; spidol & pena hanya objek utama
        bg_lab = -1
        if tot / float(wG * hG) >= .93:
            cps = [(x0 + .1 * wG, y0 + .1 * hG), (x1 - .1 * wG, y0 + .1 * hG), (x0 + .1 * wG, y1 - .1 * hG), (x1 - .1 * wG, y1 - .1 * hG)]
            full = all(self.mask[int(min(G - 1, max(0, round(py_)))), int(min(G - 1, max(0, round(px_))))] for px_, py_ in cps)
            ring = self.mask & (dist <= 2.5)
            if full and ring.any():
                cnt = np.bincount(qb.labels[ring & (qb.labels >= 0)], minlength=len(qb.palette))
                bl = int(cnt.argmax())
                if (qb.labels[self.mask] == bl).sum() > .4 * tot:
                    bg_lab = bl

        self.bg_lab = bg_lab

        def fill(k_rad, min_r, tool, tip2, op2, pri2, min_cells=3, skip_bg=False, ovl=.4, cmod=None):
            """isi tiap bagian benda dengan warna dasar + gradasi (hatch) memakai tool/ukuran tertentu."""
            items = []
            for l, cm, cts, w in parts_of(qb, min_cells):
                if skip_bg and l == bg_lab:
                    continue
                R = float(np.clip(k_rad * bd(w), min_r * mn_k, cap_r)) * (1 + (self.coarse - 1) * .6)
                rg = R / F
                er = max(0, int(round(.6 * rg)))
                inner = ndi.binary_erosion(cm & self.mask, structure=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er + 1,) * 2)) if er else cm
                if inner.sum() < 3:
                    inner = cm
                for b in range(nb):
                    reg = inner & (band == b)
                    if reg.sum() < 3:
                        continue
                    strokes = self.hatch(reg, R, ovl, angle + self.rng.uniform(-8, 8), lv.gap * .3)
                    if strokes:
                        items.append((l, b, round(R * 2), strokes))
            for l, b, d2, strokes in sorted(items, key=lambda t: (t[0], t[1], t[2])):
                c0 = adj(tuple(palb[l]), b)
                if cmod is not None:
                    c0 = cmod(c0)
                elif tool == "pencil":
                    c0 = lighter(c0, .08 + .14 * (.3 * c0[0] + .59 * c0[1] + .11 * c0[2]) / 255.0)
                self.set(tool, tip2, c0, d2 / 2, op2, pri2)
                for s in strokes:
                    sc = self.to_canvas(pts_grid=s)
                    pts = resample(sc, 14) if path_len(sc) > 14 else sc
                    self.stroke(pts, tool, pri=pri2, wobble=lv.wobble * .6, jitter=False)

        fill(1.25, 3.5, "brush", btip, bop, 0)
        Rr = max(4.0, Wpx * .012) * RS
        conts = contours_canvas(self.mask, 2.0, 3.2)
        groups = {}
        for q, nr in conts:
            qi = q - nr * (Rr * .6)
            for s0 in range(0, len(qi), 16):
                ch = qi[s0:s0 + 17]
                if len(ch) < 2:
                    continue
                mid = ch[len(ch) // 2]
                r, c = cell(mid)
                groups.setdefault((label_at(qb, mid), int(band[r, c])), []).append(ch)
        for (l, b), chs in sorted(groups.items()):
            self.set("brush", btip, adj(tuple(palb[l]), b), Rr, bop, 0)
            for ch in chs:
                self.stroke(ch, "brush", pri=0, wobble=lv.wobble * .4, jitter=False)
        self.marks.append((len(self.ops), 'bl'))
        # 4) blur (allfill solid) menyapu seluruh kanvas secara rata, sapuan besar
        if S.get("sweep", 0) > 0:
            rb = S["blur_r"]
            step = max(8.0, rb * .8)
            self.set("blur", 0, None, rb, 1.0, 1)
            k, yv = 0, 0.0
            while yv <= CANVAS - 1 + step * .5:
                yc = min(CANVAS - 1, yv)
                seg = [[0, yc], [CANVAS - 1, yc]]
                self.stroke(seg[::-1] if k % 2 else seg, "blur", pri=0, wobble=0, jitter=False)
                yv += step
                k += 1
            if S["sweep"] >= 1:
                k, xv = 0, 0.0
                while xv <= CANVAS - 1 + step * .5:
                    xc = min(CANVAS - 1, xv)
                    seg = [[xc, 0], [xc, CANVAS - 1]]
                    self.stroke(seg[::-1] if k % 2 else seg, "blur", pri=0, wobble=0, jitter=False)
                    xv += step
                    k += 1
        pass  # coretan hapus (kesalahan) dihilangkan
        self.marks.append((len(self.ops), 'sp'))
        # 5) spidol (infill solid opacity 0%) 150%: isi bentuk tiap bagian benda seperti kuas + batas antarbagian
        if S.get("parts_marker", 1) != 0:
            fill(.75, 2.4, "pen", 4, .03, 0, skip_bg=True)
        parts = parts_of(qb, 3)
        min_am = max(8, S["part_a"] * tot)
        # kerumitan: makin banyak bagian bermakna, makin lama waktu menggambar (sederhana ~50%, rumit 100%)
        n_pt = sum(1 for pt in parts if pt[1].sum() >= min_am and pt[0] != bg_lab)
        self.frac = .5 + .5 * min(1.0, max(0.0, (min(n_pt, 14) - 3) / 11.0))
        groups = {}
        for q, nr in conts:
            for s0 in range(0, len(q), 34):
                if S["marker"] == "partial" and self.rng.random() < .3:
                    continue
                ch = q[s0:s0 + 36]
                if len(ch) < 2:
                    continue
                mid = ch[len(ch) // 2]
                r, c = cell(mid)
                if label_at(qb, mid) == bg_lab:
                    continue
                groups.setdefault((label_at(qb, mid), int(band[r, c]), round(.75 * bd(Wpx) * 2)), []).append(ch)
        for l, cm, cts, w in parts:
            if not S.get("parts_marker", 1) or cm.sum() < min_am or l == bg_lab:
                continue
            Rp = .75 * bd(w)
            for q in cts:
                for run in runs_of(q, 30):
                    r, c = cell(run[len(run) // 2])
                    groups.setdefault((l, int(band[r, c]), round(Rp * 2)), []).append(run)
        for (l, b, d2), chs in sorted(groups.items() if lv.name == "jenius" else []):
            self.set("pen", 4, edge_col(adj(tuple(palb[l]), b), .85), d2 / 2, .03, 0)
            for ch in chs:
                self.stroke(ch, "pen", pri=0, wobble=lv.wobble * (1 if S["marker"] == "partial" else .3), jitter=False)
        self.marks.append((len(self.ops), 'pe'))
        # 6) pena (allfill solid) 100%: mempertegas bentuk bagian benda
        if S.get("sharpen", 0):
            if lv.name == "jenius":
                # pena allfill opacity 70%, warna lebih gelap dari spidol; lalu lekukan & tepi disempurnakan spidol allfill opacity 50%
                fill(.3, 1.0, "pencil", 1, .7, 1, skip_bg=True, cmod=lambda c: darker(c, .9))
                pcg = {}
                for l, cm, cts, w in parts_of(qb, 3):
                    if cm.sum() < max(8, S["part_a"] * tot) or l == bg_lab:
                        continue
                    ysp, xsp = np.nonzero(cm)
                    pcx_, pcy_ = xsp.mean() * F + F / 2, ysp.mean() * F + F / 2
                    Rpc = max(1.4, .45 * bd(w))
                    for q in cts:
                        for j in range(0, len(q) - 1, 14):
                            seg = []
                            for pt in q[j:j + 15]:
                                dx, dy = pcx_ - pt[0], pcy_ - pt[1]
                                dl = np.hypot(dx, dy) + 1e-6
                                kk = min(Rpc * .35, dl * .4) / dl
                                seg.append((pt[0] + dx * kk, pt[1] + dy * kk))
                            if len(seg) < 3:
                                continue
                            r_, c_ = cell(seg[len(seg) // 2])
                            pcg.setdefault((l, int(band[r_, c_]), round(Rpc * 2)), []).append(np.array(seg))
                for (l, b, d2), chs in sorted(pcg.items()):
                    self.set("pen", 1, adj(tuple(palb[l]), b), d2 / 2, .5, 1)
                    for ch in chs:
                        self.stroke(ch, "pen", pri=1, taper=True, wobble=0, jitter=False)
            else:
                fill(.3, 1.0, "pencil", 0, 1.0, 1, skip_bg=True)
        # 6b) sebelum detail: sponge blur allfill (tip 1) opacity 50% ukuran besar di sepanjang batas perubahan gradasi
        if nb > 1 and S.get("sweep", 0) > 0:
            self.marks.append((len(self.ops), 'bb'))
            tg = np.array([-1.0 / hG, 1.0 / wG])
            tg = tg / np.hypot(*tg)
            set_done = False
            for bq in range(nb - 1):
                ub0 = ((bq + .5) / (nb - 1)) * 2 - 1
                run, runs = [], []
                for lt in range(-G, G + 1):
                    px0 = cx + (wG / 2) * ub0 + tg[0] * lt
                    py0 = cy + (hG / 2) * ub0 + tg[1] * lt
                    ix_, iy_ = int(round(px0)), int(round(py0))
                    if 0 <= ix_ < G and 0 <= iy_ < G and self.mask[iy_, ix_] and dist[iy_, ix_] > 1:
                        run.append((px0, py0))
                    else:
                        if len(run) > 4:
                            runs.append(run)
                        run = []
                if len(run) > 4:
                    runs.append(run)
                for r_ in runs:
                    for i3 in range(0, len(r_) - 1, 12):
                        seg = r_[i3:i3 + 13]
                        if len(seg) < 3:
                            continue
                        if not set_done:
                            self.set("blur", 1, None, max(18.0, Wpx * .06) * min(1.5, RS), .5, 1)
                            set_done = True
                        self.stroke(np.array(seg) * F + F / 2, "blur", pri=1, wobble=0, jitter=False)
        # 6c) setelah blur: garis-garis detail digambar ulang dengan pena allfill (tip 1) opacity 60%
        if S.get("sharpen", 0):
            self.marks.append((len(self.ops), 'rd'))
            fill(.3, 1.0, "pencil", 1, .6, 1, skip_bg=True, ovl=.9)
        self.marks.append((len(self.ops), 'de'))
        # 7) pena (allfill solid) 100%: detail (mata, hidung, telinga, mulut, garis, bentuk kecil)
        if S["detail"] > 0:
            groups, fills = {}, {}
            small_max = S.get("fill_a", .012) * tot
            for l, cm, cts, w in parts_of(qd, max(3, int(S.get("det_a", .004) * tot))):
                Rq = .3 * bd(w)
                # garis detail: maksimal 2 garis per bagian
                dru = [run for q in cts for run in runs_of(q, 9, 2.0) if self.rng.random() <= min(1, S["detail"] * .9)]
                self.rng.shuffle(dru)
                for run in dru[:2]:
                    r, c = cell(run[len(run) // 2])
                    groups.setdefault((l, 1 if u[r, c] > .1 else 0, int(band[r, c]), round(Rq * 2)), []).append(run)
                if cm.sum() <= small_max and self.rng.random() < min(1, S["detail"]):
                    ys, xs = np.nonzero(cm)
                    hs = self.hatch(cm, max(Rq, 2.2), .5, 0, 0)
                    key = (l, int(band[int(ys.mean()), int(xs.mean())]), round(Rq * 2))
                    fills.setdefault(key, []).extend(self.to_canvas(pts_grid=h) for h in hs)
            for (l, b, d2), hs in sorted(fills.items()):
                cf0 = adj(tuple(qd.palette[l]), b)
                self.set("pencil", 1, lighter(cf0, .08 + .14 * (.3 * cf0[0] + .59 * cf0[1] + .11 * cf0[2]) / 255.0), d2 / 2, .6, 2)
                for h in hs:
                    self.stroke(h, "pencil", pri=2, wobble=0, jitter=False)
            for (l, cls, b, d2), runs in sorted(groups.items()):
                col = edge_col(tuple(qd.palette[l]), .45) if cls else edge_col(adj(tuple(qd.palette[l]), b), .72)
                self.set("pencil", 1, col, d2 / 2, .6, 2)
                for run in runs:
                    self.stroke(run, "pencil", pri=2, taper=True, wobble=0, jitter=False)
            self.marks.append((len(self.ops), 'gl'))
            # 8) pena (outfill solid): cahaya putih berpendar kiri-atas, bayangan gelap kanan-bawah
            L = self.target_lab[..., 0]
            okm = self.mask & (dist > 2)
            picks = {}
            gy_all, gx_all = ndi.sobel(self.target_lab[..., 0], axis=0), ndi.sobel(self.target_lab[..., 0], axis=1)
            for kind in ("glow", "dark"):
                cond = okm & (u < -.05) & (L >= np.percentile(L[okm], 60)) if (kind == "glow" and okm.any()) else \
                    (okm & (u > .25) & (L <= np.percentile(L[okm], 50)) if okm.any() else okm)
                ys, xs = np.nonzero(cond)
                if not len(xs):
                    continue
                n = int((3 + 7 * S["detail"]) if kind == "glow" else (2 + 6 * S["detail"]))
                sel = self.rng.choice(len(xs), min(len(xs), n), replace=False)
                dirs = []
                for i in sel:
                    r = self.rng.random()
                    if r < .35:
                        d = np.array([0., 1.])
                    elif r < .6:
                        d = np.array([1., 0.])
                    else:
                        gy_, gx_ = ndi.sobel(self.target_lab[..., 0], axis=0)[ys[i], xs[i]], ndi.sobel(self.target_lab[..., 0], axis=1)[ys[i], xs[i]]
                        m_ = np.hypot(gx_, gy_)
                        d = np.array([-gy_ / m_, gx_ / m_]) if m_ > 20 else np.array([1., 0.])
                    dirs.append(d)
                picks[kind] = (xs[sel], ys[sel], dirs)

            for kind, col in (("glow", (255, 255, 255)), ("dark", (50, 50, 58))):
                if kind not in picks or lv.name == "jenius":
                    continue
                xs_, ys_, dirs = picks[kind]
                if lv.name == "hebat":
                    keep_ = max(1, int(np.ceil(len(xs_) * .4)))
                    xs_, ys_ = xs_[:keep_], ys_[:keep_]
                # sapuan kuas allfill (tip 1) memanjang mengikuti bagian benda: opacity 20% ukuran besar, lalu 40% ukuran kecil
                streaks = []
                for x_, y_ in zip(xs_, ys_):
                    g_y, g_x = gy_all[y_, x_], gx_all[y_, x_]
                    th_ = float(np.arctan2(g_x, -g_y)) if np.hypot(g_x, g_y) > 20 else .6
                    lab0 = qb.labels[y_, x_]
                    pts_ = [(float(x_), float(y_))]
                    for sg in (1, -1):
                        px_, py_ = float(x_), float(y_)
                        for _ in range(6):
                            px_ += sg * np.cos(th_) * .9
                            py_ += sg * np.sin(th_) * .9
                            ix_, iy_ = int(round(px_)), int(round(py_))
                            if not (0 <= ix_ < G and 0 <= iy_ < G) or not self.mask[iy_, ix_] or qb.labels[iy_, ix_] != lab0:
                                break
                            if sg == 1:
                                pts_.append((px_, py_))
                            else:
                                pts_.insert(0, (px_, py_))
                    if len(pts_) > 3:
                        streaks.append(np.array(pts_) * F + F / 2)
                passes_ = ((.2, Rglow * 2.4, 0, 1.0),) if lv.name == "hebat" else ((.2, Rglow * 2.4, 0, 1.0), (.4, Rglow * 1.0, .2, .8))
                for op_, rr, k0, k1_ in passes_:
                    self.set("brush", 1, col, rr, op_, 2)
                    for st_ in streaks:
                        n_ = len(st_)
                        seg = st_[int(n_ * k0):max(int(n_ * k0) + 2, int(np.ceil(n_ * k1_)))]
                        self.stroke(seg, "brush", pri=2, wobble=lv.wobble * .3, jitter=False)
        # 9) finishing: sponge blur allfill (tip 1) opacity 20% pada pergantian cerah<->gelap di dalam objek
        if S["detail"] > 0:
            self.marks.append((len(self.ops), 'fb'))
            Lg = self.target_lab[..., 0]
            gyv, gxv = ndi.sobel(Lg, axis=0), ndi.sobel(Lg, axis=1)
            mag = np.hypot(gxv, gyv)
            ok2 = self.mask & (dist >= 1.5)
            ys, xs = np.nonzero(ok2 & (mag > 40))
            order = np.argsort(-mag[ys, xs])
            n_tr, chosen = int(4 + 14 * S["detail"]), []
            for oi in order:
                if len(chosen) >= n_tr:
                    break
                y_, x_ = ys[oi], xs[oi]
                if all(np.hypot(x_ - cx_, y_ - cy_) >= 4 for cx_, cy_ in chosen):
                    chosen.append((x_, y_))
            if chosen:
                self.set("blur", 1, None, max(18.0, Wpx * .05) * min(1.5, RS), .2, 2)
                for x_, y_ in chosen:
                    m_ = max(1e-6, mag[y_, x_])
                    d = np.array([-gyv[y_, x_] / m_, gxv[y_, x_] / m_])
                    c = np.array([x_, y_]) * F + F / 2
                    self.stroke([c - d * 2.2 * F, c + d * 2.2 * F], "blur", pri=2, wobble=0, jitter=False)
        # 9a) tampilan 3D: gradasi lengkungan (cv), bayangan sela (ao), tekstur halus (tx)
        if S["detail"] > 0:
            lum_ = lambda cc: .3 * cc[0] + .59 * cc[1] + .11 * cc[2]
            self.marks.append((len(self.ops), 'cv'))
            cvg = {}
            for l, cm, cts, w in parts:
                if lv.name in ("jenius", "hebat") or cm.sum() < min_am * 2 or l == bg_lab or w < Wpx * .06:
                    continue
                ysp, xsp = np.nonzero(cm)
                pcx_, pcy_ = xsp.mean() * F + F / 2, ysp.mean() * F + F / 2
                ins = max(1.5 * F, w * .275)
                for q in cts:
                    cur, rs = None, []
                    for pt in q[::2]:
                        dx, dy = pcx_ - pt[0], pcy_ - pt[1]
                        dl = np.hypot(dx, dy) + 1e-6
                        kk = min(ins, dl * .8) / dl
                        dpp = -(dx + dy) / dl / np.sqrt(2)
                        sd = 0 if dpp < -.25 else (2 if dpp > .25 else 1)
                        p2 = (pt[0] + dx * kk, pt[1] + dy * kk)
                        if cur is not None and cur[0] == sd:
                            cur[1].append(p2)
                        else:
                            if cur is not None:
                                rs.append(cur)
                            cur = (sd, [p2])
                    if cur is not None:
                        rs.append(cur)
                    for sd, pts_ in rs:
                        if sd == 1 or len(pts_) < 4:
                            continue
                        r_, c_ = cell(pts_[len(pts_) // 2])
                        cvg.setdefault((l, int(band[r_, c_]), sd, round(max(4, w * .16) * 2)), []).append(np.array(pts_))
            for (l, b, sd, d2), chs in sorted(cvg.items()):
                c0 = adj(tuple(palb[l]), b)
                self.set("brush", 1, lighter(c0, .2) if sd == 0 else darker(c0, .88), d2 / 2, .15, 2)
                for ch in chs:
                    self.stroke(ch, "brush", pri=2, taper=True, wobble=0, jitter=False)
            self.marks.append((len(self.ops), 'ao'))
            aog = {}
            offs3 = [(2, 0), (-2, 0), (0, 2), (0, -2), (2, 2), (-2, -2), (2, -2), (-2, 2)]
            for l, cm, cts, w in parts:
                if cm.sum() < min_am or l == bg_lab:
                    continue
                cands = []
                for q in cts:
                    for run in runs_of(q, 30):
                        if len(run) < 4:
                            continue
                        r_, c_ = cell(run[len(run) // 2])
                        ol = -1
                        for dx, dy in offs3:
                            L2 = qb.labels[min(G - 1, max(0, r_ + dy)), min(G - 1, max(0, c_ + dx))]
                            if L2 >= 0 and L2 != l:
                                ol = int(L2)
                                break
                        if ol < 0 or ol == bg_lab or lum_(palb[l]) > lum_(palb[ol]) + 8:
                            continue
                        cands.append(run)
                self.rng.shuffle(cands)
                for run in cands[:3]:
                    r_, c_ = cell(run[len(run) // 2])
                    aog.setdefault((l, int(band[r_, c_]), round(max(3, .45 * bd(w)) * 2)), []).append(run)
            for (l, b, d2), chs in sorted(aog.items()):
                self.set("pencil", 1, darker(adj(tuple(palb[l]), b), .8), d2 / 2, .25, 2)
                for ch in chs:
                    self.stroke(ch, "pencil", pri=2, taper=True, wobble=0, jitter=False)
            self.marks.append((len(self.ops), 'tx'))
            txg = {}
            Lg2 = self.target_lab[..., 0]
            gy2, gx2 = ndi.sobel(Lg2, axis=0), ndi.sobel(Lg2, axis=1)
            for l, cm, cts, w in parts:
                if cm.sum() < min_am * 1.5 or l == bg_lab:
                    continue
                nT = int(min(4, 1 + cm.sum() / tot * 10) * S["detail"] * (3 if self.lv.name == "hebat" else 1))
                ys_, xs_ = np.nonzero(cm & (dist > 2))
                if nT < 1 or not len(xs_):
                    continue
                half = max(2.0, w * .25 / F)
                made = 0
                for i in self.rng.permutation(len(xs_)):
                    if made >= nT:
                        break
                    x_, y_ = int(xs_[i]), int(ys_[i])
                    mg_ = np.hypot(gx2[y_, x_], gy2[y_, x_])
                    d = np.array([-gy2[y_, x_] / mg_, gx2[y_, x_] / mg_]) if mg_ > 6 else np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
                    pa, pb_ = np.array([x_, y_]) - d * half, np.array([x_, y_]) + d * half
                    ia, ib = (int(round(pa[1])), int(round(pa[0]))), (int(round(pb_[1])), int(round(pb_[0])))
                    if not (0 <= ia[0] < G and 0 <= ia[1] < G and 0 <= ib[0] < G and 0 <= ib[1] < G) or not cm[ia] or not cm[ib]:
                        continue
                    ls = int(self.rng.random() < .5)
                    txg.setdefault((l, int(band[y_, x_]), ls, round(max(1, .2 * bd(w)) * 2)), []).append(np.array([pa, pb_]) * F + F / 2)
                    made += 1
            for (l, b, ls, d2), chs in sorted(txg.items()):
                c0 = adj(tuple(palb[l]), b)
                self.set("pencil", 1, lighter(c0, .14), d2 / 2, .15, 2)
                for ch in chs:
                    self.stroke(ch, "pencil", pri=2, taper=True, wobble=0, jitter=False)
        # 9b) finishing: garis detail pada tepian antarbagian; panjang mengikuti kontras warna; pena allfill (tip 1) opacity 80%
        if S["detail"] > 0 and S.get("sharpen", 0):
            self.marks.append((len(self.ops), 'pl'))
            plg = {}
            offs = [(2, 0), (-2, 0), (0, 2), (0, -2), (2, 2), (-2, -2), (2, -2), (-2, 2)]
            for l, cm, cts, w in parts:
                if cm.sum() < min_am or l == bg_lab:
                    continue
                cands = []
                for q in cts:
                    for run in runs_of(q, 30):
                        r, c = cell(run[len(run) // 2])
                        ol = -1
                        for dx, dy in offs:
                            L2 = qb.labels[min(G - 1, max(0, r + dy)), min(G - 1, max(0, c + dx))]
                            if L2 >= 0 and L2 != l:
                                ol = int(L2)
                                break
                        if ol < 0 or ol == bg_lab:
                            continue
                        c1, c2 = np.array(palb[l], float), np.array(palb[ol], float)
                        ctr = float(np.linalg.norm(c1 - c2))
                        if ctr < 35:
                            continue
                        use = run
                        if ctr <= 110:
                            if self.rng.random() > (.25 if ctr < 60 else .7):
                                continue
                            n2 = min(len(run), 7)
                            st2 = int(self.rng.integers(0, len(run) - n2 + 1))
                            use = run[st2:st2 + n2]
                        if len(use) < 3:
                            continue
                        lum = lambda cc: .3 * cc[0] + .59 * cc[1] + .11 * cc[2]
                        dk_l = l if lum(c1) <= lum(c2) else ol
                        Rpl = max(1.2, .3 * bd(w))
                        cands.append((ctr, (dk_l, int(band[r, c]), round(Rpl * 2)), use))
                # maksimal 2 garis per bagian: kontras tertinggi
                cands.sort(key=lambda t: -t[0])
                for _, k_, use_ in cands[:2]:
                    plg.setdefault(k_, []).append(use_)
            for (l, b, d2), runs in sorted(plg.items()):
                self.set("pencil", 1, edge_col(adj(tuple(palb[l]), b), .78), d2 / 2, .8, 2)
                for run in runs:
                    self.stroke(run, "pencil", pri=2, taper=True, wobble=0, jitter=False)
        # 10) finishing akhir: tepi kanan-bawah objek diberi garis pena allfill (tip 1) opacity 60% sesuai warna
        if S["detail"] > 0:
            self.marks.append((len(self.ops), 'ed'))
            Red = max(1.2, .3 * bd(Wpx * .6))
            edg = {}
            for q, nr in contours_canvas(self.mask, 2.0, 3.2):
                for s0 in range(0, len(q), 10):
                    ch = q[s0:s0 + 11] - nr[s0:s0 + 11] * (Red * .3)
                    if len(ch) < 2:
                        continue
                    nm = nr[min(len(nr) - 1, s0 + 5)]
                    if (nm[0] + nm[1]) / np.sqrt(2) <= .35:
                        continue
                    mid = ch[len(ch) // 2]
                    r, c = cell(mid)
                    edg.setdefault((label_at(qb, mid), int(band[r, c])), []).append(ch)
            for (l, b), chs in sorted(edg.items()):
                self.set("pencil", 1, dkv(adj(tuple(palb[l]), b), .88, 26), Red, .6, 2)
                for ch in chs:
                    self.stroke(ch, "pencil", pri=2, taper=True, wobble=0, jitter=False)
        # 10b) cahaya pantulan (rf) di tepi gelap kanan-bawah + highlight tipis (hl) di sisi kiri-atas bagian cembung
        if S["detail"] > 0:
            self.marks.append((len(self.ops), 'rf'))
            Rrf = max(1.2, .3 * bd(Wpx * .6))
            rfg = {}
            for q, nr in contours_canvas(self.mask, 2.0, 3.2):
                for s0 in range(0, len(q), 10):
                    ch = q[s0:s0 + 11] - nr[s0:s0 + 11] * (Rrf * 2.2)
                    if len(ch) < 2:
                        continue
                    nm = nr[min(len(nr) - 1, s0 + 5)]
                    if (nm[0] + nm[1]) / np.sqrt(2) <= .4 or self.rng.random() < .4:
                        continue
                    mid = ch[len(ch) // 2]
                    lb = label_at(qb, mid)
                    if lb == bg_lab:
                        continue
                    r_, c_ = cell(mid)
                    rfg.setdefault((lb, int(band[r_, c_])), []).append(ch)
            for (l, b), chs in sorted(rfg.items()):
                self.set("pencil", 1, lighter(adj(tuple(palb[l]), b), .22), Rrf * .8, .3, 2)
                for ch in chs:
                    self.stroke(ch, "pencil", pri=2, taper=True, wobble=0, jitter=False)
            self.marks.append((len(self.ops), 'hl'))
            hlc = []
            for l, cm, cts, w in parts:
                if cm.sum() < min_am * 1.5 or l == bg_lab or w < Wpx * .05 or not cts:
                    continue
                q = max(cts, key=len)
                n = len(q)
                if n < 8:
                    continue
                ysp, xsp = np.nonzero(cm)
                pcx_, pcy_ = xsp.mean() * F + F / 2, ysp.mean() * F + F / 2
                best = int(np.argmin((q[:, 0] - pcx_) + (q[:, 1] - pcy_)))
                sp_ = max(3, min(8, int(round(n * .06))))
                ins = max(1.2 * F, w * .175)
                seg = []
                for j in range(-sp_, sp_ + 1):
                    pt = q[(best + j) % n]
                    dx, dy = pcx_ - pt[0], pcy_ - pt[1]
                    dl = np.hypot(dx, dy) + 1e-6
                    kk = min(ins, dl * .8) / dl
                    seg.append((pt[0] + dx * kk, pt[1] + dy * kk))
                hlc.append((int(cm.sum()), l, w, np.array(seg)))
            hlc.sort(key=lambda t: -t[0])
            hlg = {}
            for _, l, w, seg in hlc[:int(round(3 + 6 * S["detail"]))]:
                r_, c_ = cell(seg[len(seg) // 2])
                hlg.setdefault((l, int(band[r_, c_]), round(max(1.5, .25 * bd(w)) * 2)), []).append(seg)
            for (l, b, d2), chs in sorted(hlg.items()):
                self.set("pencil", 1, lighter(adj(tuple(palb[l]), b), .8), d2 / 2, .6, 2)
                for ch in chs:
                    self.stroke(ch, "pencil", pri=2, taper=True, wobble=0, jitter=False)
        # 11) garis tepian objek paling akhir: pena allfill (tip 1) opacity 30%, warna lebih gelap dari warna objek
        self.marks.append((len(self.ops), 'ol'))
        Rol = max(1.4, .3 * bd(Wpx * .6)) * 1.5
        olg = {}

        def tone_col(c, tn):
            # kiri-atas: lebih terang dari warna objek; kanan-bawah: sedikit lebih gelap
            return lighter(c, .45) if tn == 0 else (dkv(c, .88, 26) if tn == 2 else dkv(c, .96, 10))

        for q, nr in contours_canvas(self.mask, 2.0, 3.2):
            qi = q - nr * (Rol * .2)
            for s0 in range(0, len(qi), 12):
                ch = qi[s0:s0 + 13]
                if len(ch) < 2:
                    continue
                mid = ch[len(ch) // 2]
                r, c = cell(mid)
                lb = label_at(qb, mid)
                if lb == bg_lab:
                    continue
                nm = nr[min(len(nr) - 1, s0 + 6)]
                dpo = (nm[0] + nm[1]) / np.sqrt(2)
                tn = 0 if dpo < -.25 else (2 if dpo > .25 else 1)
                olg.setdefault((lb, int(band[r, c]), tn), []).append(ch)
        for (l, b, tn), chs in sorted(olg.items()):
            self.set("pencil", 1, tone_col(adj(tuple(palb[l]), b), tn), Rol * (2 if tn == 0 else 1), .3, 1)
            for ch in chs:
                self.stroke(ch, "pencil", pri=1, wobble=0, jitter=False)
        # 12) garis tepian tiap bagian objek: pena allfill (tip 1) opacity 20%, warna lebih gelap dari warna bagiannya
        self.marks.append((len(self.ops), 'op'))
        opg = {}
        for l, cm, cts, w in parts:
            if cm.sum() < min_am or l == bg_lab:
                continue
            Rop = max(1.2, .3 * bd(w)) * 1.5
            ysp, xsp = np.nonzero(cm)
            pcy_, pcx_ = ysp.mean(), xsp.mean()
            for q in cts:
                for s1 in range(0, len(q) - 1, 14):
                    ch = q[s1:s1 + 15]
                    if len(ch) < 3:
                        continue
                    mid = ch[len(ch) // 2]
                    r, c = cell(mid)
                    ddx, ddy = (mid[0] / F) - pcx_, (mid[1] / F) - pcy_
                    dpp = (ddx + ddy) / (np.hypot(ddx, ddy) + 1e-6) / np.sqrt(2)
                    tn = 0 if dpp < -.25 else (2 if dpp > .25 else 1)
                    opg.setdefault((l, int(band[r, c]), round(Rop * 2), tn), []).append(ch)
        for (l, b, d2, tn), chs in sorted(opg.items()):
            self.set("pencil", 1, tone_col(adj(tuple(palb[l]), b), tn), d2 / 2 * (2 if tn == 0 else 1), .2, 1)
            for ch in chs:
                self.stroke(ch, "pencil", pri=1, wobble=0, jitter=False)
        # 13) garis tegas tipis di tepian tiap bagian: pena allfill (tip 1) opacity 80%, warna 10% lebih gelap dari warna bagian
        self.marks.append((len(self.ops), 'ep'))
        epg = {}
        for l, cm, cts, w in parts:
            if cm.sum() < min_am or l == bg_lab:
                continue
            Rep = max(1.0, .2 * bd(w))
            for q in cts:
                for s2 in range(0, len(q) - 1, 12):
                    ch = q[s2:s2 + 13]
                    if len(ch) < 3:
                        continue
                    r_, c_ = cell(ch[len(ch) // 2])
                    epg.setdefault((l, int(band[r_, c_]), round(Rep * 2)), []).append(ch)
        for (l, b, d2), chs in sorted(epg.items()):
            self.set("pencil", 1, adj(tuple(palb[l]), b) if self.lv.name == "hebat" else dkv(adj(tuple(palb[l]), b), .9, 12), d2 / 2, .8, 1)
            for ch in chs:
                self.stroke(ch, "pencil", pri=1, wobble=0, jitter=False)
        # 14) sentuhan akhir: garis sangat tebal putih di sudut kiri-atas, warna gelap objek di sudut kanan-bawah; spidol allfill opacity 90%
        self.marks.append((len(self.ops), 'rim'))
        cl_ = [(q, nr) for q, nr in contours_canvas(self.mask, 2.0, 3.2) if len(q) >= 20]
        if cl_:
            q, nr = max(cl_, key=lambda t: len(t[0]))
            n_ = len(q)
            Rrim = max(5.0, .6 * bd(Wpx * .6))
            off = Rrim * .3
            half = max(5, int(round(n_ * .05)))
            sm = q[:, 0] + q[:, 1]
            iu, idn = int(np.argmin(sm)), int(np.argmax(sm))

            def arc(c0):
                idx = [(c0 + k) % n_ for k in range(-half, half + 1)]
                return q[idx] - nr[idx] * off

            au, ad = arc(iu), arc(idn)
            cd = ad[half]
            lb = label_at(qb, cd)
            r_, c_ = cell(cd)
            cc = adj(tuple(palb[lb]), int(band[r_, c_])) if lb >= 0 else (60, 60, 60)
            # putih: spidol beginfill solid (tip 6, solid -> opacity 0%); gelap: endfill solid (tip 7, opacity 0% -> solid); lalu disapu sponge allfill opacity 50%
            self.set("pen", 7, (255, 255, 255), Rrim, .01, 0)
            self.stroke(au, "pen", pri=0, taper=True, wobble=0, jitter=False)
            self.set("pen", 6, dkv(cc, .55, 40), Rrim, .01, 0)
            self.stroke(ad, "pen", pri=0, taper=True, wobble=0, jitter=False)
            self.set("blur", 1, None, Rrim, .7, 0)
            self.stroke(au, "blur", pri=0, wobble=0, jitter=False)
            self.stroke(ad, "blur", pri=0, wobble=0, jitter=False)
        # 15) penutup Jenius: sponge (blur) allfill opacity 10%, ukuran sangat besar, menyapu rata objek + sekelilingnya
        if getattr(self.lv, "name", "") == "jenius":
            self.marks.append((len(self.ops), 'sf'))
            ys_, xs_ = np.nonzero(self.mask)
            if len(xs_):
                sc_ = CANVAS / self.mask.shape[1]
                bw = (xs_.max() - xs_.min() + 1) * sc_
                bh = (ys_.max() - ys_.min() + 1) * sc_
                Rsf = max(40.0, max(bw, bh) * .35)
                stp = max(8.0, Rsf * .7)
                mg = Rsf * .5
                x0 = max(0.0, xs_.min() * sc_ - mg)
                x1 = min(CANVAS - 1.0, (xs_.max() + 1) * sc_ + mg)
                y0 = max(0.0, ys_.min() * sc_ - mg)
                y1 = min(CANVAS - 1.0, (ys_.max() + 1) * sc_ + mg)
                self.set("blur", 1, None, Rsf, .1, 0)
                k, yv = 0, y0
                while yv <= y1 + stp * .5:
                    yc = min(y1, yv)
                    seg = [[x0, yc], [x1, yc]]
                    self.stroke(seg[::-1] if k % 2 else seg, "blur", pri=0, wobble=0, jitter=False)
                    yv += stp
                    k += 1
        ends = [m[0] for m in self.marks[1:]] + [len(self.ops)]
        for (st, nm), en in zip(self.marks, ends):
            for o in self.ops[st:en]:
                o['ph'] = nm

    def build(self):
        lv = self.lv
        qb = quantize(self.a, lv.k_base, self.seed)
        self.qb = qb
        self.qd = quantize(self.a, lv.k_detail, self.seed + 1) if lv.k_detail else qb
        if lv.stg and contours_canvas(self.mask, 2.0, 3.2):
            self.staged()
            return self.ops
        self.background()
        self.bucket_body()
        self.paint_layers()
        pass
        self.blur_pass()
        self.tidy()
        self.outline()
        self.lights()
        return self.ops


def fit_budget(ops: List[dict], budget_s: float, rng) -> List[dict]:
    """Buang goresan prioritas rendah (2 lalu 1) sampai perkiraan biaya muat dalam anggaran."""
    ops = list(ops)
    for pri in (2, 1):
        cost = total_cost(ops)
        if cost <= budget_s:
            break
        lw = sum(op_cost(o) for o in ops if o["op"] == "stroke" and o.get("pri") == pri)
        if lw <= 0:
            continue
        keep = max(0.0, 1 - (cost - budget_s) / lw)
        ops = [o for o in ops if not (o["op"] == "stroke" and o.get("pri") == pri) or rng.random() < keep]
    # buang 'set' yang tidak diikuti goresan
    out = []
    for i, o in enumerate(ops):
        if o["op"] == "set":
            nxt = ops[i + 1] if i + 1 < len(ops) else None
            if nxt is None or nxt["op"] == "set":
                continue
        out.append(o)
    return out


def make_plan(image, level="jenius", budget_s: Optional[float] = None, seed: int = 0) -> Plan:
    """image: PIL.Image (RGBA) acuan. budget_s: batas waktu menggambar (detik); None = lama alami level."""
    from .analyse import prepare
    lv = get_level(level)
    a = prepare(image)
    natural = lv.natural_s if budget_s is None else budget_s
    best = None
    for coarse in (1.0, 1.35, 1.8):
        pl = Planner(lv, a, seed, coarse, budget_s)
        ops = pl.build()
        mand = sum(op_cost(o) for o in ops if not (o["op"] == "stroke" and o.get("pri", 0) > 0))
        best = (pl, ops)
        if mand <= natural * 1.6:
            break
    pl, ops = best
    allow = {"cupu": {"br"}, "biasa": {"sh", "br", "bl", "sp"}, "hebat": {"sh", "br", "bl", "sp", "tx", "op", "ep"}}.get(lv.name)
    if allow is not None:
        ops = [o for o in ops if not o.get("ph") or o["ph"] in allow]
    if lv.name == "hebat":
        for o in ops:
            if o.get("op") == "set" and o.get("ph") in ("tx", "op", "ep"):
                o["tool"] = "pen"
                o["radius"] = max(.8, o["radius"] / 2)
                o["opacity"] = .8 if o["ph"] == "ep" else .4
    if lv.name == "jenius":
        for o in ops:
            if o.get("op") == "set" and o.get("ph") == "de":
                o["opacity"] = .15
    ops = fit_budget(ops, natural * 1.6, np.random.default_rng(seed + 7))
    if lv.name == "jenius":
        for o in ops:
            if o.get("op") == "set" and o.get("ph") and o.get("ph") != "de" and o.get("tool") == "pencil":
                o["tool"] = "pen"
                o["radius"] = max(.8, o["radius"] / 2)
    SH = dict(sh=3.5, br=16, bl=4, bb=3, sp=16, pe=16, rd=4, de=8, gl=5, fb=3, cv=4, ao=3, tx=3, pl=7, ed=5, rf=2, hl=2, ol=7.2, op=7.2, ep=6, rim=4, sf=3)
    sums = {}
    for o in ops:
        if o.get("ph"):
            sums[o["ph"]] = sums.get(o["ph"], 0.0) + (op_cost(o) if o["op"] == "stroke" else 0.0)
    wp, sp = sum(sums.values()), sum(SH[k] for k in sums)
    for o in ops:
        if o.get("ph") and sums.get(o["ph"], 0) > 0 and sp:
            o["sc"] = SH[o["ph"]] / sp * wp / sums[o["ph"]]
    plan = Plan(ops, lv.name, natural, total_cost(ops), dict(seed=seed, bbox=[int(v) for v in a.bbox]))
    plan.meta["analysis"] = a
    plan.meta["planner"] = pl
    plan.meta["frac"] = getattr(pl, "frac", 1.0) * (max(.4, sum(v for k, v in SH.items() if allow is None or k in allow) / sum(SH.values())))
    return plan


def refine_ops(plan: Plan, canvas_rgb: np.ndarray, canvas_alpha: np.ndarray, seed: int = 99) -> List[dict]:
    """Koreksi tertutup: bandingkan kanvas game (hasil baca) dengan acuan; cat ulang piksel yang masih meleset,
    dan hapus cat yang keluar dari siluet."""
    base: Planner = plan.meta["planner"]
    lv = base.lv
    if lv.stg and getattr(base, "target_adj", None) is not None:
        return _refine_staged(base, canvas_rgb, canvas_alpha, seed)
    pl = Planner(lv, base.a, seed, 1.0)
    pl.qb, pl.qd = base.qb, base.qd
    pl.lv = Level(**{**lv.__dict__, "jitter": 0, "wobble": 0.3, "gap": 0, "color_error": 0})
    pl.sx, pl.rot, pl.tx, pl.ty = 1, 0, 0, 0
    pl.sim = cv2.resize(canvas_rgb, (G, G), interpolation=cv2.INTER_AREA).astype(np.float32)
    pl.sim_lab = rgb2lab(np.clip(pl.sim, 0, 255).astype(np.uint8))
    inner = ndi.binary_erosion(base.mask, iterations=2)
    pl.mask = inner
    fine = [Layer("pen", (0,), 7, 1.0, palette="detail", min_delta=24, overlap=1.1),
            Layer("pencil", (0,), 2.6, 1.0, palette="detail", min_delta=30, overlap=1.3)]
    pl.paint_layers(fine)
    # cat yang keluar siluet -> hapus
    al = cv2.resize(canvas_alpha.astype(np.float32), (G, G), interpolation=cv2.INTER_AREA) > 90
    out = al & ~ndi.binary_dilation(base.mask, iterations=3)
    out = ndi.binary_opening(out, iterations=1)
    if out.sum() > 12:
        pl.set("eraser", 0, None, 5, 1.0, 0)
        # hanya jika ada latar yang tidak diisi (kalau bg di-set lewat bgsw, penghapus mengembalikan warna latar)
        for s_ in pl.hatch(ndi.binary_dilation(out, iterations=1), 5, 1.5, 0, 0):
            pl.stroke(resample(pl.to_canvas(pts_grid=s_), 10), "eraser", pri=0, wobble=0, jitter=False,
                      pressure=np.full(max(2, int(path_len(pl.to_canvas(pts_grid=s_)) / 10) + 1), .9))
    strokes = [i for i, o in enumerate(pl.ops) if o["op"] == "stroke"]
    if len(strokes) > 160:
        drop = set(pl.rng.choice(strokes, len(strokes) - 160, replace=False).tolist())
        pl.ops = [o for i, o in enumerate(pl.ops) if i not in drop]
    return pl.ops


def _refine_staged(base: "Planner", canvas_rgb, canvas_alpha, seed):
    """Koreksi presisi: cat ulang sel yang warnanya masih jauh dari acuan (acuan + gradasi), pakai kuas solid kecil."""
    lv = base.lv
    pl = Planner(lv, base.a, seed, 1.0)
    pl.lv = Level(**{**lv.__dict__, "jitter": 0, "wobble": 0.2, "gap": 0, "color_error": 0})
    pl.sx, pl.rot, pl.tx, pl.ty = 1, 0, 0, 0
    cur = cv2.resize(canvas_rgb, (G, G), interpolation=cv2.INTER_AREA)
    al = cv2.resize(canvas_alpha.astype(np.float32), (G, G), interpolation=cv2.INTER_AREA) / 255.0
    cur = cur.astype(np.float32) * al[..., None] + 217 * (1 - al[..., None])
    de = delta_e(rgb2lab(np.clip(cur, 0, 255).astype(np.uint8)), rgb2lab(np.clip(base.target_adj, 0, 255).astype(np.uint8)))
    inner = ndi.binary_erosion(base.mask, iterations=3)
    cand = inner & (de > (14 if lv.name == "hebat" else 10))
    cand = ndi.binary_opening(cand, iterations=1)
    if cand.sum() < 12:
        return []
    ys, xs = np.nonzero(cand)
    cols = base.target_adj[ys, xs].astype(np.float32)
    k = int(min(12, max(2, len(xs) // 40)))
    _, lab, cen = cv2.kmeans(cols, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0), 2, cv2.KMEANS_PP_CENTERS)
    R = 5.0
    for j in range(k):
        m = np.zeros((G, G), bool)
        m[ys[lab[:, 0] == j], xs[lab[:, 0] == j]] = True
        m = ndi.binary_dilation(m, iterations=1) & inner
        strokes = pl.hatch(m, R, 1.3, 20 + 40 * j, 0)
        if not strokes:
            continue
        pl.set("brush", 0, clip_rgb(cen[j]), R, 1.0, 0)
        for s_ in strokes:
            sc = pl.to_canvas(pts_grid=s_)
            pl.stroke(resample(sc, 12) if path_len(sc) > 12 else sc, "brush", pri=0, wobble=0, jitter=False)
    strokes = [i for i, o in enumerate(pl.ops) if o["op"] == "stroke"]
    if len(strokes) > 260:
        drop = set(pl.rng.choice(strokes, len(strokes) - 260, replace=False).tolist())
        pl.ops = [o for i, o in enumerate(pl.ops) if i not in drop]
    return pl.ops
