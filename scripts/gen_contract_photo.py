"""生成一张仿真"劳动合同照片"，用于多模态上传链路的现场 demo。

为什么不用 AI 生图：AI 生成的中文几乎必然是乱码，视觉模型转录不出来，链路就断了。
这里用真实中文字体绘制 + 拍照质感处理，保证 OCR/视觉模型能逐字读出，且条款内容与
语料库（劳动合同法/劳动法/民法典）对应，提问可命中真实法条。

合同里刻意埋了 3 个"可提问"的违法点：
  1. 2 年合同试用期 6 个月   → 劳动合同法第 19 条（1 年以上不满 3 年，试用期≤2 个月）
  2. 试用期工资只有约定工资 70% → 劳动合同法第 20 条（≥80% 且不低于最低工资）
  3. 提前离职违约金 5 万元     → 劳动合同法第 25 条（除专项培训/竞业限制外不得约定违约金）

用法：python -m scripts.gen_contract_photo
产出：data/sample_uploads/contract_labor.jpg
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

random.seed(20261119)
np.random.seed(20261119)

FONT_DIR = Path("C:/Windows/Fonts")
F_SONG = str(FONT_DIR / "simsun.ttc")   # 宋体：正文
F_HEI = str(FONT_DIR / "simhei.ttf")    # 黑体：标题
F_KAI = str(FONT_DIR / "simkai.ttf")    # 楷体：手写签名

OUT = Path("data/sample_uploads/contract_labor.jpg")

# 纸张尺寸（A4 比例，约 150dpi）
PW, PH = 1400, 1980
# 画布（桌面）比纸张大，留出旋转和阴影空间
CW, CH = 1640, 2240


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def draw_wrapped(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    fnt: ImageFont.FreeTypeFont,
    fill,
    max_width: int,
    line_gap: int = 16,
) -> int:
    """按像素宽度自动换行绘制中文段落，返回结束 y。"""
    x, y = xy
    line = ""
    for ch in text:
        trial = line + ch
        if draw.textlength(trial, font=fnt) > max_width and line:
            draw.text((x, y), line, font=fnt, fill=fill)
            y += fnt.size + line_gap
            line = ch
        else:
            line = trial
    if line:
        draw.text((x, y), line, font=fnt, fill=fill)
        y += fnt.size + line_gap
    return y


def draw_star(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int, fill) -> None:
    pts = []
    for i in range(10):
        ang = math.pi / 2 + i * math.pi / 5
        rad = r if i % 2 == 0 else r * 0.42
        pts.append((cx + rad * math.cos(ang), cy - rad * math.sin(ang)))
    draw.polygon(pts, fill=fill)


def draw_seal(draw: ImageDraw.ImageDraw, cx: int, cy: int, radius: int) -> None:
    """红色圆形公章：外环 + 五角星 + 弧形公司名 + 横排'合同专用章'。"""
    red = (198, 32, 32, 230)
    ring = radius - 6
    draw.ellipse(
        [cx - ring, cy - ring, cx + ring, cy + ring],
        outline=red, width=9,
    )
    draw_star(draw, cx, cy - radius // 3, radius // 4, red)

    # 沿上半圆排公司名称
    name = "星辰科技有限公司"
    fnt = font(F_SONG, 30)
    n = len(name)
    span = math.pi * 1.15
    for i, ch in enumerate(name):
        ang = math.pi / 2 + span * (i / (n - 1) - 0.5)
        bx = cx + (radius - 34) * math.cos(ang)
        by = cy - (radius - 34) * math.sin(ang)
        layer = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.text((4, 2), ch, font=fnt, fill=red)
        layer = layer.rotate(-math.degrees(math.pi / 2 - ang), resample=Image.BICUBIC)
        draw.bitmap((int(bx - 24), int(by - 24)), layer)

    fnt2 = font(F_HEI, 32)
    draw.text((cx - 62, cy + 12), "合同", font=fnt2, fill=red)
    draw.text((cx - 62, cy + 50), "专用章", font=fnt2, fill=red)


def build_paper() -> Image.Image:
    """绘制纸张正文（不含拍照效果）。"""
    paper = Image.new("RGB", (PW, PH), (252, 250, 243))
    d = ImageDraw.Draw(paper)

    ink = (28, 28, 30)
    M = 110  # 页边距

    # 标题
    title = "劳 动 合 同 书"
    ft = font(F_HEI, 62)
    tw = d.textlength(title, font=ft)
    d.text(((PW - tw) / 2, 78), title, font=ft, fill=ink)
    d.line([(M, 168), (PW - M, 168)], fill=(120, 120, 120), width=2)

    fb = font(F_SONG, 34)       # 正文
    fs = font(F_SONG, 32)       # 稍小正文
    fh = font(F_HEI, 36)        # 条款小标题

    y = 205

    def para(text: str, fnt=fb, gap: int = 12) -> None:
        nonlocal y
        y = draw_wrapped(d, text, (M, y), fnt, ink, PW - 2 * M, line_gap=gap) + 8

    para("甲方（用人单位）：星辰科技有限公司")
    para("乙方（劳动者）：张伟")
    para(
        "甲乙双方根据《中华人民共和国劳动法》《中华人民共和国劳动合同法》"
        "及有关法律法规，本着平等自愿、协商一致的原则，订立本合同，共同遵守。",
        fs,
    )

    def clause(head: str, body: str) -> None:
        nonlocal y
        d.text((M, y), head, font=fh, fill=ink)
        y += fh.size + 10
        para(body, fs)

    clause(
        "一、合同期限",
        "第一条  本合同为固定期限劳动合同，自2025年3月1日起至2027年2月28日止，"
        "共二年。其中试用期六个月，自2025年3月1日起至2025年8月31日止。",
    )
    clause(
        "二、工作内容与地点",
        "第二条  乙方在甲方研发部门担任软件工程师，工作地点为甲方办公场所。",
    )
    clause(
        "三、劳动报酬",
        "第三条  乙方转正后月工资为人民币15000元；试用期工资为人民币10000元"
        "（约为约定工资的百分之七十）。甲方于每月15日以货币形式支付乙方工资。",
    )
    clause(
        "四、社会保险",
        "第四条  甲乙双方依法参加社会保险，由甲方办理参保手续并按规定缴纳社会保险费。",
    )
    clause(
        "五、违约责任",
        "第五条  乙方如在合同期内提前离职，应向甲方支付违约金人民币50000元。",
    )
    clause(
        "六、工作时间",
        "第六条  乙方每日工作八小时，每周工作四十小时。甲方安排乙方加班的，"
        "依法支付加班工资。",
    )

    # 落款
    y += 30
    d.text((M, y), "甲方（盖章）：星辰科技有限公司", font=fs, fill=ink)
    d.text((PW - M - 420, y), "乙方（签字）：", font=fs, fill=ink)
    y += 78
    d.text((M, y), "法定代表人：李明", font=fs, fill=ink)
    y += 78
    d.text((M, y), "签订日期：2025年2月20日", font=fs, fill=ink)

    # 手写签名（楷体、蓝色、略倾斜）
    sig = font(F_KAI, 46)
    sl = Image.new("RGBA", (260, 90), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sl)
    sd.text((6, 6), "张伟", font=sig, fill=(26, 52, 128, 235))
    sl = sl.rotate(-6, resample=Image.BICUBIC, expand=True)
    paper.paste(sl, (PW - M - 300, y - 92), sl)

    # 公章：盖在落款区下方的空白处，避免压住任何文字（真实感 + 可读）
    seal_layer = Image.new("RGBA", paper.size, (0, 0, 0, 0))
    sd2 = ImageDraw.Draw(seal_layer)
    draw_seal(sd2, M + 120, y + 130, 86)
    paper = Image.alpha_composite(paper.convert("RGBA"), seal_layer).convert("RGB")

    return paper


def add_photo_effect(paper: Image.Image) -> Image.Image:
    """纸张 → 桌面上的"照片"：旋转、投影、光照不均、轻微噪点。"""
    canvas = Image.new("RGB", (CW, CH), (58, 55, 50))

    # 轻微旋转
    paper = paper.rotate(-0.9, resample=Image.BICUBIC, expand=True, fillcolor=(252, 250, 243))
    px = (CW - paper.width) // 2
    py = (CH - paper.height) // 2 - 10

    # 投影
    shadow = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rectangle(
        [px + 6, py + 12, px + paper.width + 6, py + paper.height + 12],
        fill=(0, 0, 0, 150),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(18))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), shadow).convert("RGB")

    canvas.paste(paper, (px, py))

    arr = np.asarray(canvas).astype(np.float32)
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w]

    # 光照：左上偏亮、右下略暗（非常克制，别影响可读）
    light = 1.06 - 0.10 * (xx / w) - 0.06 * (yy / h)
    arr *= light[..., None]

    # 轻微噪点
    arr += np.random.normal(0, 2.2, arr.shape)

    # 四角暗角
    cx, cy = w / 2, h / 2
    dist = np.sqrt(((xx - cx) / (w / 2)) ** 2 + ((yy - cy) / (h / 2)) ** 2)
    vignette = np.clip(1.04 - 0.10 * dist**2, 0.82, 1.0)
    arr *= vignette[..., None]

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    paper = build_paper()
    photo = add_photo_effect(paper)
    photo.save(OUT, format="JPEG", quality=92, subsampling=0)
    print(f"已生成：{OUT.resolve()}")
    print(f"尺寸：{photo.size}")


if __name__ == "__main__":
    main()
