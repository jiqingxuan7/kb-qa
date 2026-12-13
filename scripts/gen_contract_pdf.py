"""生成带真实文本层的劳动合同 PDF，作为无 VISION_API_KEY 时的 demo 保底素材。

项目机制（multimodal/parsers.py）：
- JPG/PNG  → 走视觉模型逐字转录，没配 VISION_API_KEY 就失败
- PDF 有文字层 → pymupdf 直抽，零 key、免费、确定

所以这张 PDF 与 contract_labor.jpg 内容一致，但现场无论有没有视觉 key 都能演示
"上传合同 → 抽文字 → 检索法条 → 作答"的完整链路。

用法：python -m scripts.gen_contract_pdf
产出：data/sample_uploads/contract_labor.pdf
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

OUT = Path("data/sample_uploads/contract_labor.pdf")
FONT = "C:/Windows/Fonts/simhei.ttf"

# 与图片版一致的合同正文（段落，标题单独处理）
TITLE = "劳动合同书"
PARAS: list[tuple[str, bool]] = [
    ("甲方（用人单位）：星辰科技有限公司", False),
    ("乙方（劳动者）：张伟", False),
    ("甲乙双方根据《中华人民共和国劳动法》《中华人民共和国劳动合同法》及有关法律法规，"
     "本着平等自愿、协商一致的原则，订立本合同，共同遵守。", False),
    ("一、合同期限", True),
    ("第一条  本合同为固定期限劳动合同，自2025年3月1日起至2027年2月28日止，共二年。"
     "其中试用期六个月，自2025年3月1日起至2025年8月31日止。", False),
    ("二、工作内容与地点", True),
    ("第二条  乙方在甲方研发部门担任软件工程师，工作地点为甲方办公场所。", False),
    ("三、劳动报酬", True),
    ("第三条  乙方转正后月工资为人民币15000元；试用期工资为人民币10000元"
     "（约为约定工资的百分之七十）。甲方于每月15日以货币形式支付乙方工资。", False),
    ("四、社会保险", True),
    ("第四条  甲乙双方依法参加社会保险，由甲方办理参保手续并按规定缴纳社会保险费。", False),
    ("五、违约责任", True),
    ("第五条  乙方如在合同期内提前离职，应向甲方支付违约金人民币50000元。", False),
    ("六、工作时间", True),
    ("第六条  乙方每日工作八小时，每周工作四十小时。甲方安排乙方加班的，依法支付加班工资。", False),
    ("", False),
    ("甲方（盖章）：星辰科技有限公司            乙方（签字）：张伟", False),
    ("法定代表人：李明                          签订日期：2025年2月20日", False),
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)  # A4
    cjk = pymupdf.Font(fontfile=FONT)            # 用 Font 对象测宽 + 绘制
    page.insert_font(fontname="cjk", fontfile=FONT)

    W = page.rect.width
    M = 62
    usable = W - 2 * M

    size_title, size_head, size_body = 20, 12.5, 11.5
    leading = 19
    y = 70

    def put(text: str, size: float) -> None:
        nonlocal y
        page.insert_text((M, y), text, fontname="cjk", fontsize=size, color=(0.08, 0.08, 0.1))
        y += leading

    # 标题居中
    tw = cjk.text_length(TITLE, fontsize=size_title)
    page.insert_text(((W - tw) / 2, y), TITLE, fontname="cjk", fontsize=size_title, color=(0.08, 0.08, 0.1))
    y += 14
    page.draw_line((M, y), (W - M, y), color=(0.5, 0.5, 0.5), width=0.8)
    y += 30

    for text, is_head in PARAS:
        if not text:
            y += 10
            continue
        size = size_head if is_head else size_body
        # 按宽度手动折行（中文字体需自行断行）
        line = ""
        for ch in text:
            trial = line + ch
            if cjk.text_length(trial, fontsize=size) > usable and line:
                put(line, size)
                line = ch
            else:
                line = trial
        if line:
            put(line, size)
        if is_head:
            y += 2

    doc.save(OUT, garbage=4, deflate=True)
    doc.close()
    print(f"已生成：{OUT.resolve()}")


if __name__ == "__main__":
    main()
