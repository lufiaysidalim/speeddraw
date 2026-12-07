"""Antarmuka baris perintah.

  speeddraw-bot play --url file:///.../index.html --players "Cupu=cupu,Jenius=jenius" --time 60
  speeddraw-bot preview --word jeruk --level jenius --out jeruk.png
  speeddraw-bot icons                # daftar kata yang punya icon
"""
import argparse, sys
from . import reference


def main(argv=None):
    ap = argparse.ArgumentParser(prog="speeddraw-bot", description="Pemain otomatis Speed Draw")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play", help="mainkan game di browser")
    p.add_argument("--url", required=True)
    p.add_argument("--players", required=True, help='contoh: "Budi=jenius,Sari=hebat,Andi=biasa"')
    p.add_argument("--time", type=int, default=60, choices=[0, 60, 300, 600])
    p.add_argument("--theme")
    p.add_argument("--fraction", type=float, default=.3, help="porsi waktu yang dipakai menggambar (default 0.3)")
    p.add_argument("--headed", action="store_true", help="tampilkan jendela browser")
    p.add_argument("--no-web", action="store_true", help="jangan cari gambar di internet untuk kata tanpa icon")
    p.add_argument("--shots", help="folder screenshot hasil")
    v = sub.add_parser("preview", help="simulasi tanpa browser -> PNG")
    v.add_argument("--word"); v.add_argument("--image"); v.add_argument("--level", default="jenius")
    v.add_argument("--budget", type=float); v.add_argument("--out", default="preview.png"); v.add_argument("--seed", type=int, default=0)
    sub.add_parser("icons", help="daftar icon bawaan")
    a = ap.parse_args(argv)
    if a.cmd == "icons":
        for w, i in sorted(reference.words().items()):
            print("%-22s %-10s %s" % (w, i["theme"], i["en"]))
    elif a.cmd == "preview":
        from .planner import make_plan
        from .preview import render_plan
        img = reference.get_reference(a.word or "", a.image, web=False)
        if img is None:
            sys.exit("Tidak ada acuan. Pakai --word (kata bawaan) atau --image.")
        plan = make_plan(img, a.level, a.budget, a.seed)
        render_plan(plan).save(a.out)
        print("%s: %d goresan, tool=%s, %d warna -> %s" % (a.level, plan.stroke_count(), "/".join(plan.tools_used()), plan.colors_used(), a.out))
    else:
        from .player import play_match
        players = {}
        for kv in a.players.split(","):
            n, _, lv = kv.partition("=")
            players[n.strip()] = lv.strip() or "biasa"
        play_match(a.url, players, a.time, a.theme, headless=not a.headed, fraction=a.fraction, web=not a.no_web, shots=a.shots)


if __name__ == "__main__":
    main()
