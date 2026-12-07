"""Analisis gambar acuan: mask objek, kuantisasi warna (k-means di ruang Lab), kontur."""
from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.cluster import KMeans

CANVAS = 720          # ukuran kanvas game (satuan)
G = 240               # ukuran grid analisis
F = CANVAS / G        # 3 satuan kanvas per sel grid


@dataclass
class Analysis:
    rgb: np.ndarray      # (G,G,3) uint8, warna acuan (di luar objek = warna latar acuan)
    mask: np.ndarray     # (G,G) bool, objek
    lab: np.ndarray      # (G,G,3) float32
    bbox: Tuple[int, int, int, int]   # x0,y0,x1,y1 (grid)

    @property
    def L(self):
        return self.lab[..., 0]


def rgb2lab(rgb):
    return cv2.cvtColor(rgb.astype(np.uint8).reshape(-1, 1, 3) if rgb.ndim == 2 else rgb.astype(np.uint8),
                        cv2.COLOR_RGB2LAB).astype(np.float32) * np.array([100 / 255, 1, 1], np.float32) \
        - np.array([0, 128, 128], np.float32)


def delta_e(a, b):
    return np.sqrt(((a - b) ** 2).sum(-1))


def _clean_mask(m):
    m = m.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    m = ndi.binary_fill_holes(m).astype(np.uint8)
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        keep = [i + 1 for i, s in enumerate(sizes) if s >= max(30, .003 * m.sum() + 1)]
        m = np.isin(lab, keep).astype(np.uint8)
    return m.astype(bool)


def prepare(img: Image.Image, fill: float = 0.86) -> Analysis:
    """Letakkan objek di tengah grid GxG dengan margin; kembalikan Analysis."""
    arr = np.array(img.convert("RGBA"))
    alpha = arr[..., 3]
    rgb = arr[..., :3].astype(np.float32)
    has_alpha = (alpha < 250).mean() > .02
    if has_alpha:
        mask = alpha > 100
        white = np.full_like(rgb, 255)
        rgb = np.where(mask[..., None], rgb, white)
    else:
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        bgc = np.median(border, 0)
        mask = np.sqrt(((rgb - bgc) ** 2).sum(-1)) > 30
        # buang latar yang menyambung ke tepi, simpan bagian dalam
        mask = ndi.binary_fill_holes(mask)
    mask = _clean_mask(mask)
    if not mask.any():
        mask = np.ones(mask.shape, bool)
    ys, xs = np.where(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop_rgb, crop_m = rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    h, w = crop_m.shape
    sc = fill * G / max(h, w)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    # warna: isi piksel di luar mask dengan warna terdekat dalam objek supaya tepi tidak berubah putih
    idx = ndi.distance_transform_edt(~crop_m, return_distances=False, return_indices=True)
    filled = crop_rgb[idx[0], idx[1]]
    rs = cv2.resize(filled, (nw, nh), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(crop_m.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA) > .5
    out_rgb = np.full((G, G, 3), 255, np.float32)
    out_m = np.zeros((G, G), bool)
    ox, oy = (G - nw) // 2, (G - nh) // 2
    out_rgb[oy:oy + nh, ox:ox + nw] = rs
    out_m[oy:oy + nh, ox:ox + nw] = ms
    out_m = _clean_mask(out_m)
    out_rgb = np.where(out_m[..., None], out_rgb, 255).astype(np.uint8)
    ys, xs = np.where(out_m)
    return Analysis(out_rgb, out_m, rgb2lab(out_rgb), (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


@dataclass
class Quant:
    labels: np.ndarray    # (G,G) int, -1 di luar objek
    palette: np.ndarray   # (k,3) uint8
    lab_pal: np.ndarray   # (k,3)
    areas: np.ndarray


def quantize(a: Analysis, k: int, seed: int = 0, min_area: int = 25) -> Quant:
    pix = a.lab[a.mask]
    k = max(1, min(k, len(np.unique(a.rgb[a.mask].reshape(-1, 3), axis=0))))
    rng = np.random.default_rng(seed)
    sub = pix[rng.choice(len(pix), min(len(pix), 12000), replace=False)]
    km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(sub)
    lab_img = np.full(a.mask.shape, -1, np.int32)
    lab_img[a.mask] = km.predict(pix)
    # haluskan label supaya tidak berbintik
    sm = cv2.medianBlur((lab_img + 1).astype(np.uint8), 5).astype(np.int32) - 1
    lab_img = np.where(a.mask & (sm >= 0), sm, lab_img)
    # gabungkan pulau kecil ke tetangga terbanyak
    for l in range(k):
        comp, n = ndi.label(lab_img == l)
        for c in range(1, n + 1):
            cm = comp == c
            if cm.sum() < min_area:
                ring = ndi.binary_dilation(cm, iterations=2) & ~cm & (lab_img >= 0)
                if ring.any():
                    vals, cnt = np.unique(lab_img[ring], return_counts=True)
                    lab_img[cm] = vals[cnt.argmax()]
    used = [l for l in range(k) if (lab_img == l).any()]
    remap = {l: i for i, l in enumerate(used)}
    lab_img = np.vectorize(lambda v: remap.get(v, -1))(lab_img).astype(np.int32)
    pal = np.zeros((len(used), 3), np.uint8)
    areas = np.zeros(len(used))
    for i in range(len(used)):
        m = lab_img == i
        pal[i] = np.round(a.rgb[m].mean(0))
        areas[i] = m.sum()
    order = np.argsort(-areas)
    inv = np.zeros(len(used), int)
    inv[order] = np.arange(len(used))
    lab_img = np.where(lab_img >= 0, inv[np.clip(lab_img, 0, None)], -1)
    pal, areas = pal[order], areas[order]
    return Quant(lab_img, pal, rgb2lab(pal.reshape(-1, 1, 3)).reshape(-1, 3), areas)


def contours_canvas(mask_grid: np.ndarray, smooth: float = 2.0, spacing: float = 3.0):
    """Kontur luar objek dalam koordinat kanvas, sudah dihaluskan & diresampel. Mengembalikan list (pts, normals-luar)."""
    big = cv2.resize(mask_grid.astype(np.float32), (CANVAS, CANVAS), interpolation=cv2.INTER_CUBIC) > .5
    cs, _ = cv2.findContours(big.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        p = c[:, 0, :].astype(np.float32)
        if len(p) < 20:
            continue
        p = np.stack([ndi.gaussian_filter1d(p[:, 0], smooth, mode="wrap"), ndi.gaussian_filter1d(p[:, 1], smooth, mode="wrap")], 1)
        seg = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        n = max(8, int(cum[-1] / spacing))
        t = np.linspace(0, cum[-1], n, endpoint=False)
        full = np.vstack([p, p[:1]])
        q = np.stack([np.interp(t, cum, full[:, 0]), np.interp(t, cum, full[:, 1])], 1)
        tang = np.roll(q, -2, 0) - np.roll(q, 2, 0)
        tang /= (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-6)
        nr = np.stack([tang[:, 1], -tang[:, 0]], 1)
        # arahkan normal ke luar
        probe = q + nr * 2.5
        pi = np.clip(probe.astype(int), 0, CANVAS - 1)
        inside = big[pi[:, 1], pi[:, 0]].mean()
        if inside > .5:
            nr = -nr
        out.append((q, nr))
    return out
