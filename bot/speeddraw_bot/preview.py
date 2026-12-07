"""Pratinjau tanpa browser: menggambar rencana (Plan) ke kanvas PIL dengan perkiraan sederhana mesin kuas game."""
import cv2
import numpy as np
from PIL import Image
from .analyse import CANVAS
from .levels import TOOL_PMIN


def render_plan(plan, bg=(217, 217, 217), upto=None) -> Image.Image:
    W = CANVAS
    paint = np.zeros((W, W, 3), np.float32)
    alpha = np.zeros((W, W), np.float32)
    bgc = np.array(bg, np.float32)
    st = dict(tool="pencil", tip=0, rgb=(0, 0, 0), radius=3, opacity=1.0)
    ops = plan.ops if upto is None else plan.ops[:upto]

    def composite():
        base = np.ones((W, W, 3), np.float32) * bgc
        return base * (1 - alpha[..., None]) + paint * alpha[..., None]

    for o in ops:
        if o["op"] == "set":
            st.update({k: o[k] for k in ("tool", "tip", "opacity")})
            if o.get("rgb") is not None:
                st["rgb"] = o["rgb"]
            if o.get("radius") is not None:
                st["radius"] = o["radius"]
        elif o["op"] == "bg":
            bgc = np.array(st["rgb"], np.float32)
        elif o["op"] == "stroke":
            pts = np.array(o["pts"], np.float32)
            tool, tip, R, op = st["tool"], st["tip"], st["radius"], st["opacity"]
            pm = TOOL_PMIN.get(tool, .6)
            m = np.zeros((W, W), np.float32)
            for i in range(len(pts) - 1):
                r = max(.75, R * (pm + (1 - pm) * float(pts[i, 2])))
                cv2.line(m, tuple(np.round(pts[i, :2]).astype(int)), tuple(np.round(pts[i + 1, :2]).astype(int)), 1.0, max(1, int(round(2 * r))), cv2.LINE_AA)
            if tool == "spray":
                rng = np.random.default_rng(1)
                m = (m * (rng.random((W, W)) < .35)).astype(np.float32)
            if tip in (3, 4, 6, 7) and tool != "eraser":
                m = cv2.GaussianBlur(m, (0, 0), max(1.0, R * .35)) * 1.25
                m = np.clip(m, 0, 1)
            if tool == "eraser":
                a = np.clip(m * op, 0, 1)
                alpha *= (1 - a)
            elif tool == "blur":
                cur = composite()
                bl = cv2.GaussianBlur(cur, (0, 0), 4)
                mm = np.clip(m * .8, 0, 1)[..., None]
                newc = cur * (1 - mm) + bl * mm
                paint = newc
                alpha = np.where(m > 0, 1.0, alpha).astype(np.float32)
                paint = np.where(alpha[..., None] > 0, paint, 0)
            else:
                a = np.clip(m * op, 0, 1)
                col = np.array(st["rgb"], np.float32)
                paint = np.where(a[..., None] > 0, (paint * alpha[..., None] * (1 - a[..., None]) + col * a[..., None]) /
                                 np.maximum(1e-4, alpha[..., None] * (1 - a[..., None]) + a[..., None]), paint)
                alpha = alpha * (1 - a) + a
        elif o["op"] == "fill":
            cur = composite().astype(np.uint8)
            mask = np.zeros((W + 2, W + 2), np.uint8)
            cv2.floodFill(cur.copy(), mask, (int(o["x"]), int(o["y"])), (0, 0, 0), (12,) * 3, (12,) * 3, 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY)
            fm = mask[1:-1, 1:-1].astype(bool)
            col = np.array(st["rgb"], np.float32)
            paint[fm] = col
            alpha[fm] = 1.0
    return Image.fromarray(np.clip(composite(), 0, 255).astype(np.uint8))
