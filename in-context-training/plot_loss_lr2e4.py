import re
from collections import defaultdict

LOG = '/nvmedata/workspace2/users/hxh/LTX-2/preprocess_and_train_lr2e4.log'

sd = defaultdict(list)
with open(LOG) as f:
    for line in f:
        m = re.search(r'Step (\d+)/\d+ - Loss: ([\d.]+)', line)
        if m:
            sd[int(m.group(1))].append(float(m.group(2)))

steps = sorted(sd)
avgs = [(s, sum(sd[s])/len(sd[s])) for s in steps]

def ma(data, w=5):
    res = []
    for i in range(len(data)):
        c = data[max(0, i-w+1):i+1]
        res.append(sum(v for _, v in c) / len(c))
    return res

smooth = ma(avgs, w=5)
raw_y = [v for _, v in avgs]

W, H = 78, 24
ymin, ymax = 0, min(0.55, max(raw_y) * 1.05)
xmin, xmax = steps[0], steps[-1]

canvas = [[' '] * W for _ in range(H)]

for s, v in avgs:
    if v > ymax:
        continue
    x = int((s - xmin) / (xmax - xmin) * (W - 1)) if xmax > xmin else 0
    y = int((1 - (v - ymin) / (ymax - ymin)) * (H - 1))
    x, y = max(0, min(W-1, x)), max(0, min(H-1, y))
    if canvas[y][x] == ' ':
        canvas[y][x] = '.'

for i, (s, v) in enumerate(zip(steps, smooth)):
    if v > ymax:
        continue
    x = int((s - xmin) / (xmax - xmin) * (W - 1)) if xmax > xmin else 0
    y = int((1 - (v - ymin) / (ymax - ymin)) * (H - 1))
    x, y = max(0, min(W-1, x)), max(0, min(H-1, y))
    canvas[y][x] = '#'

print()
print('  lr=2e-4 训练 Loss 曲线   (. 原始单步  # 移动平均 w=5)')
print()
for i, row in enumerate(canvas):
    v = ymax - (ymax - ymin) * i / (H - 1)
    print(f'{v:5.3f} |{"".join(row)}|')
print(f'      +{"-" * W}+')
print(f'       {xmin:<12}{" " * (W//2 - 8)}step{" " * (W//2 - 8)}{xmax:>6}')
print()
print(f'  起始均值: {smooth[0]:.4f} @ step {steps[0]}')
print(f'  当前均值: {smooth[-1]:.4f} @ step {steps[-1]}')
print(f'  最低点:   {min(raw_y):.4f} @ step {steps[raw_y.index(min(raw_y))]}')
print(f'  总下降:   {(smooth[0] - smooth[-1]) / smooth[0] * 100:.1f}%')
