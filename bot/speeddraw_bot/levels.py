"""Definisi level pemain: semakin tinggi level, semakin banyak tool dan semakin rapi pemakaiannya."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# radius kuas = diameter dasar * rm / 2  (sama dengan tabel CFG di game)
TOOL_RM = {"pencil": 1, "pen": 2, "crayon": 2, "brush": 3, "eraser": 2, "blur": 2, "spray": 3, "bucket": 1}
# pmin: tekanan minimum tiap tool (dari CFG di game)
TOOL_PMIN = {"pencil": .3, "pen": .75, "crayon": .6, "brush": .45, "eraser": .5, "blur": .5, "spray": .6, "bucket": 1}


@dataclass
class Layer:
    """Satu lapis pengecatan: area dicat dengan garis-garis arsir (hatch)."""
    tool: str
    tips: Tuple[int, ...]        # pilihan ujung kuas (0 solid, 1 opacity datar, 3/4/6/7 gradasi)
    radius: float                # radius kuas dalam satuan kanvas (720)
    opacity: float = 1.0
    palette: str = "base"        # 'base' (K warna) | 'detail' (K2 warna)
    band: bool = False           # hanya cat pita tepi (sisa dari lapis sebelumnya)
    where: str = "all"           # 'all' | 'dark' | 'light' (area bayangan / cahaya)
    tone: float = 0.0            # >0 terangkan warna, <0 gelapkan
    priority: int = 0            # 0 wajib, 1 penting, 2 hiasan (dibuang dulu kalau waktu mepet)
    overlap: float = 1.5         # jarak arsir = radius * overlap
    min_delta: float = 0.0       # (palette detail) hanya cat bila beda warna > ini


@dataclass
class Level:
    name: str
    title: str
    k_base: int
    k_detail: int
    natural_s: float             # lama menggambar alami (detik) sebelum dipotong anggaran waktu
    layers: List[Layer]
    # kesalahan "manusiawi"
    jitter: float = 0.0          # geser/rotasi gambar (px kanvas)
    wobble: float = 0.0          # goyangan garis (px)
    color_error: float = 0.0     # peluang warna meleset
    gap: float = 0.0             # peluang arsir terlewat
    # fitur
    outline: Optional[str] = None        # None | 'partial' | 'full' | 'full+inner'
    outline_tool: str = "pencil"
    outline_radius: float = 2.4
    outline_pressure: bool = False
    background: str = "none"             # none | solid | scene
    ground_shadow: bool = False
    eraser_tidy: bool = False
    bucket_body: bool = False            # ember cat untuk badan utama (butuh outline tertutup)
    blur: int = 0                        # jumlah goresan sponge blur
    highlights: str = "none"             # none | crayon | glow
    spray: bool = False
    refine_passes: int = 0               # koreksi tertutup: bandingkan kanvas vs acuan
    mistake: bool = False                # kesalahan pemula: salah hapus
    stg: Optional[dict] = None           # resep bertahap: bayangan crayon -> dasar kuas -> blur -> spidol -> pensil
    bucket_bg: Optional[int] = None      # ember untuk latar (nomor ujung) setelah bentuk tertutup
    bucket_first: bool = False           # pemula: ember mengisi seluruh kertas dulu


LEVELS: Dict[str, Level] = {
    "cupu": Level(
        "cupu", "AI Cupu", k_base=3, k_detail=0, natural_s=12,
        layers=[Layer("crayon", (0,), 20, 1.0, overlap=2.0)],
        jitter=6, wobble=4.5, color_error=.3, gap=.3, outline="partial", outline_radius=2.6, mistake=True,
        bucket_first=True, stg=dict(shadow="hard", grad=0, bands=1, rmul=1.7, brush_tip=0, sweep=0, blur_r=36, marker="partial", detail=0, part_a=.02, parts_marker=0, sh_rows=3)),
    "biasa": Level(
        "biasa", "AI Biasa", k_base=5, k_detail=6, natural_s=32,
        layers=[Layer("pen", (0,), 15, 1.0, overlap=1.15),
                Layer("crayon", (0,), 8, .9, band=True, priority=1, overlap=1.15)],
        jitter=1.5, wobble=1.8, color_error=.05, gap=.06, outline="full", outline_tool="pen", outline_radius=2.8,
        eraser_tidy=True, bucket_bg=1,
        stg=dict(shadow="soft", grad=.6, bands=3, rmul=1.3, brush_tip=4, sweep=.5, blur_r=36, marker="full", detail=.4, sharpen=0, part_a=.05, det_a=.02, fill_a=.01, sh_rows=5)),
    "hebat": Level(
        "hebat", "AI Hebat", k_base=8, k_detail=12, natural_s=60,
        layers=[Layer("brush", (1,), 20, .55, overlap=1.8),
                Layer("pen", (0,), 11, 1.0, band=True, overlap=1.1),
                Layer("crayon", (0,), 6, .95, palette="detail", min_delta=9, priority=1, overlap=1.1),
                Layer("brush", (4, 3), 12, .38, where="dark", tone=-.35, priority=1, overlap=1.8),
                Layer("brush", (4,), 10, .40, where="light", tone=.45, priority=2, overlap=1.8)],
        outline="full+inner", outline_radius=2.2, outline_pressure=True,
        background="solid", ground_shadow=True, eraser_tidy=True, blur=14, highlights="crayon", bucket_bg=3, refine_passes=1,
        stg=dict(shadow="soft", grad=1, bands=5, rmul=1.1, brush_tip=4, sweep=.8, blur_r=44, marker="full", detail=.75, sharpen=.6, part_a=.02, det_a=.006, fill_a=.012, sh_rows=6)),
    "jenius": Level(
        "jenius", "AI Jenius", k_base=12, k_detail=24, natural_s=100,
        layers=[Layer("brush", (1,), 22, .5, overlap=1.8),
                Layer("pen", (0,), 12, 1.0, band=True, overlap=1.1),
                Layer("crayon", (0,), 6.5, .95, palette="detail", min_delta=6, priority=1, overlap=1.05),
                Layer("brush", (3, 4, 6, 7), 13, .36, where="dark", tone=-.32, priority=1, overlap=1.8),
                Layer("brush", (4, 6, 7), 11, .38, where="light", tone=.50, priority=1, overlap=1.8),
                Layer("pencil", (0,), 2.6, 1.0, palette="detail", band=True, min_delta=14, priority=2, overlap=1.4)],
        outline="full+inner", outline_radius=2.2, outline_pressure=True,
        background="solid", ground_shadow=True, eraser_tidy=True, bucket_body=True, blur=40,
        highlights="glow", spray=True, refine_passes=2, bucket_bg=6,
        stg=dict(shadow="soft", grad=1, bands=7, rmul=1.0, brush_tip=4, sweep=1, blur_r=50, marker="full", detail=1, sharpen=1, part_a=.007, det_a=.002, fill_a=.015, sh_rows=7)),
}
ALIASES = {"1": "cupu", "2": "biasa", "3": "hebat", "4": "jenius", "ai cupu": "cupu", "ai biasa": "biasa",
           "ai hebat": "hebat", "ai jenius": "jenius"}


def get_level(name) -> Level:
    key = str(name).strip().lower()
    key = ALIASES.get(key, key)
    if key not in LEVELS:
        raise ValueError("Level tidak dikenal: %r (pilih: %s)" % (name, ", ".join(LEVELS)))
    return LEVELS[key]
