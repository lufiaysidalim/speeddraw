from speeddraw_bot import make_plan
from speeddraw_bot.reference import builtin_icon

def test_levels():
    img = builtin_icon("jeruk")
    counts = {}
    for lv in ("cupu", "biasa", "hebat", "jenius"):
        pl = make_plan(img, lv, 15, 1)
        assert pl.ops and pl.cost_s <= 120
        counts[lv] = pl.stroke_count()
    assert counts["cupu"] < counts["jenius"]
