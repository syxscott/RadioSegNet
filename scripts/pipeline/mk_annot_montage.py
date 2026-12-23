# -*- coding: utf-8 -*-
from PIL import Image, ImageDraw, ImageFont
import os
PROJ = r"D:\文档\硕士\学习\RadioSegNet"
FONT = r"C:\Windows\Fonts\msyh.ttc"
picks = [("xiao2017", "fig1", "A"), ("xiao2017", "fig1", "F2"), ("xiao2017", "fig1", "H1"),
         ("xiao2017", "fig2", "A1"), ("xiao2017", "fig2", "B2"), ("xiao2017", "fig2", "F"),
         ("xy2022", "plate01", "1"), ("xy2022", "plate04", "7"), ("xy2022", "plate07", "2"),
         ("xy2022", "plate11", "9"), ("xy2022", "plate13", "3"), ("xy2022", "plate30", "1")]
TH = 430
tiles = []
for d, pl, pn in picks:
    p = os.path.join(PROJ, "data", "production", d, "full", pl, f"{pl}_{pn}_full.png")
    if not os.path.exists(p):
        continue
    im = Image.open(p).convert("RGB")
    sc = TH / im.height
    tiles.append((im.resize((max(1, int(im.width * sc)), TH), Image.LANCZOS), f"{pl}_{pn}"))
cols = 4
cw = max(t[0].width for t in tiles)
ch = TH
rows = (len(tiles) + cols - 1) // cols
canvas = Image.new("RGB", (cols * (cw + 8) + 8, rows * (ch + 34) + 8), (250, 250, 250))
dr = ImageDraw.Draw(canvas)
f = ImageFont.truetype(FONT, 28)
for i, (im, t) in enumerate(tiles):
    r, c = divmod(i, cols)
    x = 8 + c * (cw + 8); y = 8 + r * (ch + 34)
    canvas.paste(im, (x, y + 30))
    dr.text((x, y + 2), t, font=f, fill=(0, 0, 0))
canvas.save(os.path.join(PROJ, "assets", "annot_summary_montage.png"))
print("saved", canvas.size)
