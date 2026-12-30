import base64, io, sys
from pathlib import Path
from PIL import Image
import numpy as np
from resize import cubic


def png(x):
    f = io.BytesIO()
    Image.fromarray(x).save(f, format="PNG")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>4× super-resolution</title><style>
body{background:#11181d;color:#eef3ee;max-width:1050px;margin:auto;padding:4vw;font:16px/1.5 system-ui}
h1{letter-spacing:-2px;font-size:42px;margin:0}strong{color:#87e1ba}select{padding:9px;background:#27363c;color:white;border-radius:7px;font-size:15px;margin:5px}
section{position:relative;overflow:hidden;background:black}img{display:block;width:100%;image-rendering:pixelated}#right{position:absolute;inset:0;clip-path:inset(0 0 0 50%)}#bar{position:absolute;height:100%;background:white;left:50%;top:0;width:2px}
input{width:100%;accent-color:#87e1ba}footer{color:#9eb3bc;margin-top:20px}label{display:inline-block}
</style><strong>IMAGE COMPARISON</strong><h1>4× super-resolution</h1>
<p>Select two methods and drag the slider to compare matching crops. Original shows the high-resolution reference.</p>
<label>Sample <select id="scene"></select></label> <label>Left <select id="a"></select></label> <label>Right <select id="b"></select></label>
<section><img id="left" alt="Left output"><img id="right" alt="Right output"><div id="bar"></div></section>
<input id="slider" aria-label="Comparison position" type="range" value="50" min="0" max="100">
<footer>SelfExSR 4× pairs. Center crops after full-image inference. 13,811 bytes including weights.</footer><script>const data="""
import json

data = {}
for i in [-11, 43, 100, 67, 81, 34, 41, 62, -14, -7]:
    d = {}
    for j, name in enumerate(["Bicubic", "Neural network", "Original"]):
        a = np.array(Image.open(f"{i}_{j}.png"))
        h, w = a.shape[:2]
        d[name] = png(a[h // 2 - 115 : h // 2 + 115, w // 2 - 164 : w // 2 + 164])
    data[("Set14" if i < 0 else "Urban100") + f" / {abs(i):03}"] = d
html += (
    json.dumps(data)
    + """;
const el=id=>document.getElementById(id);
function fill(id,obj){for(const name of Object.keys(obj))el(id).add(new Option(name,name))}
fill('scene',data);
for(const id of ['a','b'])fill(id,Object.values(data)[0]);
el('b').selectedIndex=1;
function show(){let d=data[el('scene').value];el('left').src=d[el('a').value];el('right').src=d[el('b').value];let p=el('slider').value+'%';el('bar').style.left=p;el('right').style.clipPath='inset(0 0 0 '+p+')'}
document.oninput=show;show()</script></html>"""
)
Path("comparison.html").write_text(html, encoding="utf8")
