"""Mencari gambar acuan: icon bawaan (offline), file sendiri, atau pencarian 'icon colour <nama>' di internet."""
import io, json, os, re, unicodedata
from typing import Optional
import numpy as np
from PIL import Image

DATA = os.path.join(os.path.dirname(__file__), "data")
_WORDS = None


def words() -> dict:
    global _WORDS
    if _WORDS is None:
        with open(os.path.join(DATA, "words.json"), encoding="utf-8") as f:
            _WORDS = json.load(f)
    return _WORDS


def slugify(w: str) -> str:
    t = unicodedata.normalize("NFKD", w.lower()).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")


def builtin_icon(word: str) -> Optional[Image.Image]:
    """Icon bawaan (488 kata soal) dari data/icons.zip atau folder data/icons. None kalau tidak ada."""
    info = words().get(word.strip().lower())
    name = (info["slug"] if info else slugify(word)) + ".png"
    path = os.path.join(DATA, "icons", name)
    if os.path.exists(path):
        return Image.open(path).convert("RGBA")
    zp = os.path.join(DATA, "icons.zip")
    if os.path.exists(zp):
        import zipfile
        with zipfile.ZipFile(zp) as z:
            if name in z.namelist():
                return Image.open(io.BytesIO(z.read(name))).convert("RGBA")
    return None


def from_file(path: str) -> Image.Image:
    return Image.open(path).convert("RGBA")


def search_web(word: str, english: str = "", timeout: float = 8.0) -> Optional[Image.Image]:
    """Cari '<icon colour nama>' di Wikimedia Commons, lalu unduh gambar pertama yang cocok."""
    import requests
    queries = ["icon colour " + (english or word), "icon colour " + word]
    for q in queries:
        try:
            r = requests.get("https://commons.wikimedia.org/w/api.php", timeout=timeout, params={
                "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6, "gsrlimit": 12,
                "gsrsearch": q, "prop": "imageinfo", "iiprop": "url|mime", "iiurlwidth": 420})
            pages = sorted((r.json().get("query", {}).get("pages", {})).values(), key=lambda p: p.get("index", 0))
            bad = re.compile(r"logo|flag|map|diagram|chart|emblem|symbol|sign|button|template|screenshot", re.I)
            for p in pages:
                if bad.search(p.get("title", "")):
                    continue
                url = (p.get("imageinfo") or [{}])[0].get("thumburl")
                if not url:
                    continue
                img = requests.get(url, timeout=timeout).content
                return Image.open(io.BytesIO(img)).convert("RGBA")
        except Exception:
            continue
    return None


def get_reference(word: str, image_path: Optional[str] = None, web: bool = True) -> Optional[Image.Image]:
    if image_path:
        return from_file(image_path)
    img = builtin_icon(word)
    if img is None and web:
        info = words().get(word.strip().lower(), {})
        img = search_web(word, info.get("en", ""))
    return img
