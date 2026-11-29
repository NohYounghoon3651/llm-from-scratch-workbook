"""빌드한 슬라이드 PDF의 레이아웃 점검: 영역 밖 글자, 링크 줄 넘침, 글자 겹침.

사용법: cd tools/slides/build && python ../qa.py ch02-student.pdf ...
"""
import html, re, subprocess, sys

def words(page, W, H):
    return [(float(a) / W * 13.333, float(b) / H * 7.5, float(c) / W * 13.333, float(d) / H * 7.5, html.unescape(w))
            for a, b, c, d, w in re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>', page)]

total = 0
for pdf in sys.argv[1:]:
    xml = subprocess.run(["pdftotext", "-bbox", pdf, "-"], capture_output=True, text=True).stdout
    for pi, p in enumerate(xml.split("<page ")[1:], 1):
        W = float(re.search(r'width="([\d.]+)"', p).group(1)); H = float(re.search(r'height="([\d.]+)"', p).group(1))
        ws = words(p, W, H)
        bar = [y0 for x0, y0, x1, y1, w in ws if w == "GitHub" and y0 > 6.55 and x0 < 0.8]
        issues = []
        for x0, y0, x1, y1, w in ws:
            on_bar = any(abs(y0 - b) < 0.08 for b in bar)
            if on_bar and x1 > 12.25: issues.append(f"링크줄 넘침:{w}")
            if not on_bar and ((6.82 < y1 < 7.02) or y1 > 7.42 or x1 > 12.95): issues.append(f"영역 밖:{w}@{y1:.2f}")
        # 겹침: 같은 줄 높이의 서로 다른 단어 상자가 크게 겹치면 문제
        for i in range(len(ws)):
            a = ws[i]
            for b in ws[i + 1:i + 40]:
                ix = min(a[2], b[2]) - max(a[0], b[0]); iy = min(a[3], b[3]) - max(a[1], b[1])
                if ix > 0.04 and iy > 0.05:
                    sa = (a[2] - a[0]) * (a[3] - a[1]); sb = (b[2] - b[0]) * (b[3] - b[1])
                    if ix * iy > 0.35 * min(sa, sb): issues.append(f"겹침:{a[4]}|{b[4]}")
        if issues:
            total += 1
            print(pdf, pi, issues[:4])
print("문제 있는 슬라이드:", total)
