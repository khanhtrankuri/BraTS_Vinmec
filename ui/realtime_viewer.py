"""Client-side tri-planar slice viewer: slices follow the slider *while dragging*.

Streamlit's native ``st.slider`` only reports its value on mouse release, and each change triggers a full
server rerun + render. Here every slice of the three planes is pre-rendered once (current sequence, overlay,
opacity, regions, contour mode) as JPEG and embedded in a small HTML/JS component. Changing the slice swaps
the image client-side on the ``input`` event, so no server round trip is needed.

Rendering uses exactly the same functions as before (``viz.display_slice`` / ``to_gray_rgb`` /
``overlay_regions``), so orientation (radiological convention), colours and windowing are unchanged.
Controls: drag the slider, use the arrow keys on a focused slider, or scroll the mouse wheel over an image.
"""
from __future__ import annotations

import base64
import io
import json

import numpy as np
import streamlit.components.v1 as components
from PIL import Image

from neuroguard import config
from neuroguard import visualization as viz

PLANES = ("axial", "coronal", "sagittal")


def _jpeg_b64(rgb: np.ndarray, quality: int = 88) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, subsampling=0)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_stack(mri_ras: np.ndarray, window, seg_ras: np.ndarray | None, opacity: float, regions: tuple,
                 boundary: bool) -> dict:
    """All slices of the three planes as base64 JPEG lists (plain data, cacheable with st.cache_data)."""
    out = {}
    for plane in PLANES:
        n = mri_ras.shape[viz.PLANE_AXIS[plane]]
        frames = []
        for i in range(n):
            rgb = viz.to_gray_rgb(viz.display_slice(mri_ras, plane, i), window)
            if seg_ras is not None:
                rgb = viz.overlay_regions(rgb, viz.display_slice(seg_ras, plane, i), opacity, regions, boundary)
            frames.append(_jpeg_b64(np.ascontiguousarray(rgb)))
        out[plane] = frames
    return out


def show(frames: dict, zooms_ras, start: dict, key: str, legend_regions: tuple | None = None, height: int = 560) -> None:
    """Embed the viewer. ``start`` = initial index per plane; ``key`` scopes the remembered slice positions."""
    panels = []
    for plane in PLANES:
        h, w = Image.open(io.BytesIO(base64.b64decode(frames[plane][0]))).size[::-1]
        aspect = viz.display_aspect(np.asarray(zooms_ras), plane)  # row spacing / column spacing
        left, right, top, bottom = viz.PLANE_LABELS[plane]
        panels.append({"plane": plane, "n": len(frames[plane]), "start": int(start[plane]),
                       "ratio": f"{w} / {h * aspect:.4f}", "labels": [left, right, top, bottom]})
    legend = ""
    if legend_regions:
        legend = "".join(f"<span class='lg'><i style='background:rgb{tuple(config.REGION_COLORS[r])}'></i>{r}</span>"
                         for r in legend_regions)
    data = json.dumps({"frames": frames, "panels": panels, "key": key})
    html = f"""
<style>
  body{{margin:0;background:transparent;font-family:"Source Sans Pro",sans-serif;color:#e6e6e6}}
  .row{{display:flex;gap:18px}} .col{{flex:1;min-width:0}}
  .hdr{{display:flex;justify-content:space-between;font-size:14px;margin:2px 2px 0}} .hdr b{{color:#4fc3f7;font-weight:600}}
  input[type=range]{{width:100%;accent-color:#4fc3f7;margin:6px 0 8px}}
  .wrap{{position:relative;background:#000;border-radius:4px;overflow:hidden;cursor:ns-resize}}
  .wrap img{{display:block;width:100%;height:100%;object-fit:fill}}
  .t{{position:absolute;color:#fff;font-weight:700;font-size:13px;text-shadow:0 0 3px #000;pointer-events:none}}
  .tl{{left:6px;top:50%;transform:translateY(-50%)}} .tr{{right:6px;top:50%;transform:translateY(-50%)}}
  .tt{{top:4px;left:50%;transform:translateX(-50%)}} .tb{{bottom:4px;left:50%;transform:translateX(-50%)}}
  .cap{{text-align:center;font-size:12px;color:#9aa4b1;margin-top:4px}}
  .lg{{margin-right:10px;font-size:12px}} .lg i{{display:inline-block;width:10px;height:10px;margin-right:4px;border-radius:2px}}
</style>
<div class="row" id="root"></div>
<div style="margin-top:6px">{legend}</div>
<script>
const D = {data};
const root = document.getElementById("root");
const store = (() => {{ try {{ return window.localStorage; }} catch (e) {{ return null; }} }})();
D.panels.forEach(p => {{
  const sk = "ng_slice_" + D.key + "_" + p.plane;
  let idx = p.start;
  if (store && store.getItem(sk) !== null) {{ const v = parseInt(store.getItem(sk)); if (v >= 0 && v < p.n) idx = v; }}
  const name = p.plane.charAt(0).toUpperCase() + p.plane.slice(1);
  const col = document.createElement("div"); col.className = "col";
  col.innerHTML = `<div class="hdr"><span>${{name}} slice</span><b class="val"></b></div>
    <input type="range" min="0" max="${{p.n - 1}}" step="1">
    <div class="wrap" style="aspect-ratio:${{p.ratio}}"><img draggable="false">
      <span class="t tl">${{p.labels[0]}}</span><span class="t tr">${{p.labels[1]}}</span>
      <span class="t tt">${{p.labels[2]}}</span><span class="t tb">${{p.labels[3]}}</span></div>
    <div class="cap"></div>`;
  root.appendChild(col);
  const r = col.querySelector("input"), img = col.querySelector("img"), val = col.querySelector(".val"), cap = col.querySelector(".cap");
  const frames = D.frames[p.plane];
  const set = i => {{
    idx = Math.max(0, Math.min(p.n - 1, i));
    r.value = idx; val.textContent = idx; cap.textContent = `${{name}} ${{idx}}/${{p.n - 1}}`;
    img.src = "data:image/jpeg;base64," + frames[idx];
    if (store) {{ try {{ store.setItem(sk, idx); }} catch (e) {{}} }}
  }};
  r.addEventListener("input", e => set(parseInt(e.target.value)));      // fires continuously while dragging
  col.querySelector(".wrap").addEventListener("wheel", e => {{ e.preventDefault(); set(idx + (e.deltaY > 0 ? -1 : 1)); }},
                                                {{passive: false}});
  set(idx);
}});
// preload so the first drag is smooth
setTimeout(() => D.panels.forEach(p => D.frames[p.plane].forEach(f => {{ const im = new Image(); im.src = "data:image/jpeg;base64," + f; }})), 50);
const fit = () => {{
  const h = Math.ceil(document.body.getBoundingClientRect().height) + 6;
  try {{ if (window.frameElement) {{ window.frameElement.style.height = h + "px"; window.frameElement.height = h;
    const c = window.frameElement.parentElement;  // Streamlit element wrapper keeps the initial height otherwise
    if (c && c.getAttribute("data-testid") === "stElementContainer") {{
      c.style.setProperty("height", h + "px", "important"); c.style.setProperty("min-height", h + "px", "important");
      c.style.setProperty("flex", "0 0 " + h + "px", "important"); }} }} }} catch (e) {{}}
  window.parent.postMessage({{isStreamlitMessage: true, type: "streamlit:setFrameHeight", height: h}}, "*");
}};
document.body.style.overflow = "hidden";
new ResizeObserver(fit).observe(document.getElementById("root")); window.addEventListener("load", fit); setTimeout(fit, 100);
</script>
"""
    components.html(html, height=height, scrolling=False)
