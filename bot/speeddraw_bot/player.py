"""Pemain otomatis: menggabungkan acuan -> rencana -> eksekusi di browser -> koreksi -> kirim."""
import time
from typing import Dict, List, Optional
import numpy as np

from .driver import SpeedDraw
from .levels import get_level
from .planner import make_plan, refine_ops, op_cost
from .reference import get_reference


def draw_turn(game: SpeedDraw, level: str, turn: Dict, image_path: Optional[str] = None, fraction: float = .3,
              web: bool = True, seed: Optional[int] = None, refine: bool = True, log=print) -> Dict:
    """Gambar satu giliran. turn = hasil game.begin_turn(). Waktu menggambar <= fraction * batas waktu (default 30%)."""
    lv = get_level(level)
    word = turn["word"]
    img = get_reference(word, image_path, web)
    if img is None:
        raise RuntimeError("Tidak ada gambar acuan untuk %r. Beri --image atau aktifkan pencarian web." % word)
    limit = turn.get("limit", 0)
    budget = limit * (.78 if lv.refine_passes else .93) if limit else 480.0
    seed = seed if seed is not None else int(time.time()) % 100000
    plan = make_plan(img, lv.name, budget_s=budget, seed=seed)
    log("[%s] %s: %d goresan, tool=%s, %d warna, rencana %.1f dtk (anggaran %.1f dtk)" %
        (lv.title, word, plan.stroke_count(), "/".join(plan.tools_used()), plan.colors_used(), plan.natural_s, budget))
    t0 = time.time()
    budget *= plan.meta.get("frac", 1.0)
    game.run_ops(plan.ops, seconds=budget)
    used = time.time() - t0
    if refine and lv.refine_passes:
        for k in range(lv.refine_passes):
            if limit and used > fraction * limit:
                break
            rgb, al = game.read_canvas()
            extra = refine_ops(plan, rgb, al, seed=seed + 100 + k)
            n = sum(1 for o in extra if o["op"] == "stroke")
            log("   koreksi #%d: %d goresan tambahan" % (k + 1, n))
            if n < 4:
                break
            t1 = time.time()
            game.run_ops(extra, seconds=max(1.0, min(6.0, sum(op_cost(o) for o in extra))))
            used += time.time() - t1
    ce = game.color_err
    log("   selesai dalam %.1f dtk nyata; selisih warna rata-rata %.1f (maks %d) dari %d pergantian warna" %
        (time.time() - t0, (sum(ce) / len(ce)) if ce else 0, max(ce) if ce else 0, len(ce)))
    return dict(word=word, level=lv.name, seconds=time.time() - t0, strokes=plan.stroke_count(), plan=plan)


def play_match(url: str, players: Dict[str, str], time_s: int = 60, theme: Optional[str] = None, headless: bool = True,
               image_dir: Optional[str] = None, fraction: float = .3, web: bool = True, wait_human: bool = False,
               shots: Optional[str] = None, log=print):
    """Mainkan satu permainan penuh. players: {"nama": "jenius", ...}. Nama yang tidak ada di dict dianggap manusia."""
    import os
    with SpeedDraw(url, headless=headless) as game:
        game.setup(list(players.keys()), time_s, theme)
        game.start()
        n = 0
        while True:
            name = game.wait_ready(timeout=60 if wait_human else 20)
            if name is None:
                break
            turn = game.begin_turn()
            lvl = players.get(name)
            if lvl:
                res = draw_turn(game, lvl, turn, None, fraction, web, log=log)
                if shots:
                    os.makedirs(shots, exist_ok=True)
                    game.page.screenshot(path=os.path.join(shots, "%02d_%s_%s.png" % (n, name, turn["word"].replace(" ", "_"))))
                game.submit()
            else:
                log("[%s] giliran manusia: menunggu…" % name)
                game.page.wait_for_function("!document.getElementById('game').classList.contains('on')", timeout=(time_s or 600) * 1000 + 5000)
            n += 1
        if shots:
            os.makedirs(shots, exist_ok=True)
            game.page.screenshot(path=os.path.join(shots, "hasil.png"))
        log("Selesai: %d giliran. Error halaman: %s" % (n, game.errors or "tidak ada"))
        return dict(turns=n, errors=list(game.errors))
