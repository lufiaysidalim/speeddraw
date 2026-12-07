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
        if self.lv.jitter:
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
        lv, S, a = self.lv, self.lv.stg, self.a
        x0, y0, x1, y1 = a.bbox
        wG, hG = x1 - x0 + 1, y1 - y0 + 1
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        Wpx = max(wG, hG) * F
        nb = int(S["bands"])
        yy, xx = np.mgrid[:G, :G]
        u = np.clip(((xx - cx) / (wG / 2) + (yy - cy) / (hG / 2)) / 2, -1, 1)
        band = np.round((u + 1) / 2 * (nb - 1)).astype(int) if nb > 1 else np.zeros((G, G), int)

        def adj(c, b):
            ub = ((b / (nb - 1) * 2 - 1) if nb > 1 else 0) * S["grad"]
            return lighter(c, .2 * -ub) if ub < 0 else darker(c, 1 - .3 * ub)

        qb, qd = self.qb, self.qd
        palb = qb.palette.copy()
        for i in range(len(palb)):
            if lv.color_error and self.rng.random() < lv.color_error:
                palb[i] = hsv_shift(tuple(palb[i]), self.rng.choice([-1, 1]) * self.rng.uniform(.06, .22))
        dist = ndi.distance_transform_edt(self.mask)
        shR = max(7.0, Wpx * .05)
        Rm = max(2.6, Wpx * .014)
        Rd = max(1.3, Rm * .4)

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

        # 1) pemula: ember mengisi kertas; warna latar
        if lv.bucket_first:
            self.set("bucket", 0, lighter(hsv_shift(tuple(palb[min(1, len(palb) - 1)]), .3), .75), 2, 1.0, 0)
            self.ops.append(dict(op="fill", x=18.0, y=18.0, pri=0))
        bgc = self.background()
        # 2) bayangan datar di kanan-bawah
        shy = min(G - 2, y1 + hG * .012) * F
        sx0 = (x0 + wG * .14) * F
        sx1 = min(G - 2, x1 + wG * .1) * F
        rows = []
        for j in range(4):
            yj = min(CANVAS - 2, shy + j * shR * .5)
            sh = wG * .03 * j * F
            rows.append(np.array([[min(CANVAS - 2, sx0 + sh), yj], [min(CANVAS - 2, sx1 + sh * .5), yj + self.rng.uniform(-1, 1)]]))
        soft = S["shadow"] == "soft"
        self.set("crayon", 4 if soft else 0, (46, 46, 52), shR, .03 if soft else .6, 0)
        for r in rows:
            self.stroke(r, "crayon", pri=0, wobble=lv.wobble * .4, jitter=False)
        # 3) kuas solid warna dasar + gradasi
        R = S["rbase"] * self.coarse
        rg = R / F
        er = max(1, int(round(.95 * rg)))
        body = ndi.binary_erosion(self.mask, structure=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er + 1,) * 2))
        order = np.argsort(-qb.areas)
        angle = self.rng.uniform(0, 180) if lv.jitter else 40
        for l in order:
            for b in range(nb):
                reg = (qb.labels == l) & (band == b)
                if reg.sum() < 8:
                    continue
                pm = ndi.binary_dilation(reg, iterations=max(1, int(rg * .5))) & body
                if pm.sum() < 4:
                    continue
                strokes = self.hatch(pm, R, .5, angle + self.rng.uniform(-8, 8), lv.gap * .3)
                if not strokes:
                    continue
                self.set("brush", 0, adj(tuple(palb[l]), b), R, 1.0, 0)
                for s in strokes:
                    sc = self.to_canvas(pts_grid=s)
                    pts = resample(sc, 14) if path_len(sc) > 14 else sc
                    self.stroke(pts, "brush", pri=0, wobble=lv.wobble * .9, jitter=False)
        # kuas kecil menyusuri tepi (rapi sampai garis bentuk)
        Rr = max(4.0, Wpx * .012)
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
            self.set("brush", 0, adj(tuple(palb[l]), b), Rr, 1.0, 0)
            for ch in chs:
                self.stroke(ch, "brush", pri=0, wobble=lv.wobble * .4, jitter=False)
        # 4) blur
        if S["blur"] > 0:
            self.set("blur", 0, None, shR * .9, .5, 1)
            for r in rows:
                self.stroke(r, "blur", pri=1, wobble=0, jitter=False)
            rb = S["blur_r"]
            self.set("blur", 0, None, rb, .6, 1)
            inner = ndi.binary_erosion(self.mask, iterations=2)
            for k, st in enumerate(self.hatch(inner, rb, 1.5 / max(.4, S["blur"]), 0, 0)):
                if k % 2:
                    st = st[::-1]
                self.stroke(self.to_canvas(pts_grid=st), "blur", pri=1, wobble=0, jitter=False)
            rbe = max(3.0, Wpx * .008)
            self.set("blur", 0, None, rbe, .8, 1)
            for q, nr in conts:
                qi = q - nr * (rbe * .5)
                for ci, s0 in enumerate(range(0, len(qi), 22)):
                    if S["blur"] < .7 and ci % 2:
                        continue
                    ch = qi[s0:s0 + 23]
                    if len(ch) > 1:
                        self.stroke(ch, "blur", pri=1, wobble=0, jitter=False)
        self.mistake()
        # 5) spidol solid: bentuk benda, warna benda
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
                groups.setdefault((label_at(qb, mid), int(band[r, c])), []).append(ch)
        for (l, b), chs in sorted(groups.items()):
            self.set("pen", 0, darker(adj(tuple(palb[l]), b), .82), Rm, 1.0, 0)
            for ch in chs:
                self.stroke(ch, "pen", pri=0, wobble=lv.wobble * (1 if S["marker"] == "partial" else .3), jitter=False)

        def region_runs(K, l, min_d, maxlen):
            """polyline batas bidang label l yang tidak berimpit dengan tepi objek."""
            out = []
            for q, nr in contours_canvas(K.labels == l, 2.5, 3.2):
                keep = np.array([dist[cell(p)] > min_d for p in q])
                run = []
                for p, k in zip(q, keep):
                    if k:
                        run.append(p)
                    else:
                        if len(run) >= 4:
                            out += [np.array(run[i:i + maxlen]) for i in range(0, len(run), maxlen) if len(run[i:i + maxlen]) > 2]
                        run = []
                if len(run) >= 4:
                    out += [np.array(run[i:i + maxlen]) for i in range(0, len(run), maxlen) if len(run[i:i + maxlen]) > 2]
            return out
        if S["inner"]:
            groups = {}
            for l in range(len(palb)):
                if qb.areas[l] < 30:
                    continue
                for run in region_runs(qb, l, 2.5, 12):
                    if self.rng.random() > .75:
                        continue
                    r, c = cell(run[len(run) // 2])
                    groups.setdefault((l, int(band[r, c])), []).append(run)
            for (l, b), runs in sorted(groups.items()):
                self.set("pen", 0, darker(adj(tuple(palb[l]), b), .78), Rm * .6, 1.0, 1)
                for run in runs:
                    self.stroke(run, "pen", pri=1, wobble=0, jitter=False)
        # 6) pensil solid: detail, cahaya putih kiri-atas, bayangan gelap kanan-bawah
        if S["detail"] > 0:
            groups = {}
            for l in range(len(qd.palette)):
                if qd.areas[l] < 20:
                    continue
                for run in region_runs(qd, l, 2.0, 9):
                    if self.rng.random() > S["detail"] * .5:
                        continue
                    r, c = cell(run[len(run) // 2])
                    uu = u[r, c]
                    groups.setdefault((l, 1 if uu > .1 else 0, int(band[r, c])), []).append(run)
            for (l, cls, b), runs in sorted(groups.items()):
                col = darker(tuple(qd.palette[l]), .45) if cls else darker(adj(tuple(qd.palette[l]), b), .72)
                self.set("pencil", 0, col, Rd, 1.0, 2)
                for run in runs:
                    self.stroke(run, "pencil", pri=2, taper=True, wobble=0, jitter=False)
            L = self.target_lab[..., 0]
            ok = self.mask & (dist > 2) & (u < -.05)
            if ok.any():
                ys, xs = np.nonzero(ok & (L >= np.percentile(L[ok], 60)))
                if len(xs):
                    sel = self.rng.choice(len(xs), min(len(xs), int(4 + 16 * S["detail"])), replace=False)
                    pts = [np.array([xs[i], ys[i]]) * F + F / 2 for i in sel]
                    self.set("spray", 1, (255, 255, 255), max(6.0, Wpx * .025), .5, 2)
                    for c in pts:
                        self.stroke([c, c + [3, 2]], "spray", pri=2, slow=True, jitter=False)
                    self.set("pencil", 0, (255, 255, 255), Rd * 1.3, .95, 2)
                    for c in pts:
                        self.stroke([c, c + [4, 2.5]], "pencil", pri=2, taper=True, jitter=False)
        # 7) ember latar
        if lv.bucket_bg is not None:
            dom = tuple(palb[0])
            self.set("bucket", int(lv.bucket_bg), lighter(hsv_shift(dom, .42), .5), 2, .85, 0)
            self.ops.append(dict(op="fill", x=30.0, y=30.0, pri=0))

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
        self.mistake()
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
    natural = lv.natural_s if budget_s is None else min(lv.natural_s, budget_s)
    best = None
    for coarse in (1.0, 1.35, 1.8):
        pl = Planner(lv, a, seed, coarse)
        ops = pl.build()
        mand = sum(op_cost(o) for o in ops if not (o["op"] == "stroke" and o.get("pri", 0) > 0))
        best = (pl, ops)
        if mand <= natural * 1.6:
            break
    pl, ops = best
    ops = fit_budget(ops, natural * 1.6, np.random.default_rng(seed + 7))
    plan = Plan(ops, lv.name, natural, total_cost(ops), dict(seed=seed, bbox=[int(v) for v in a.bbox]))
    plan.meta["analysis"] = a
    plan.meta["planner"] = pl
    return plan


def refine_ops(plan: Plan, canvas_rgb: np.ndarray, canvas_alpha: np.ndarray, seed: int = 99) -> List[dict]:
    """Koreksi tertutup: bandingkan kanvas game (hasil baca) dengan acuan; cat ulang piksel yang masih meleset,
    dan hapus cat yang keluar dari siluet."""
    base: Planner = plan.meta["planner"]
    lv = base.lv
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
