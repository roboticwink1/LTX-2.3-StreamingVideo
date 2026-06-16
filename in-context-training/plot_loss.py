import re
from collections import defaultdict
import sys

def parse_log(filepath):
    sd = defaultdict(list)
    try:
        with open(filepath) as f:
            for line in f:
                m = re.search(r'Step (\d+)/\d+ - Loss: ([\d.]+)', line)
                if m:
                    sd[int(m.group(1))].append(float(m.group(2)))
    except FileNotFoundError:
        return []
    steps = sorted(sd)
    return [(s, sum(sd[s])/len(sd[s])) for s in steps]

def moving_avg(data, window=10):
    result = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        chunk = data[start:i+1]
        result.append(sum(v for _,v in chunk) / len(chunk))
    return result

# 读取两个实验的数据
log1 = '/nvmedata/workspace2/users/hxh/LTX-2/preprocess_and_train.log'
log2 = '/nvmedata/workspace2/users/hxh/LTX-2/preprocess_and_train_lr2e4.log'

data1 = parse_log(log1)  # lr=5e-5
data2 = parse_log(log2)  # lr=2e-4

# ASCII 折线图
def ascii_plot(datasets, labels, width=80, height=25):
    all_vals = [v for d in datasets for _,v in d]
    if not all_vals:
        print("no data")
        return
    ymin, ymax = 0, min(1.0, max(all_vals) * 1.1)
    all_steps = [s for d in datasets for s,_ in d]
    xmin, xmax = min(all_steps), max(all_steps)

    canvas = [[' '] * width for _ in range(height)]

    colors = ['*', 'o']
    for di, (data, sym) in enumerate(zip(datasets, colors)):
        steps = [s for s,_ in data]
        vals = [v for _,v in data]
        ma = moving_avg(data, window=10)

        for i, (s, v) in enumerate(zip(steps, ma)):
            if xmax == xmin: continue
            x = int((s - xmin) / (xmax - xmin) * (width - 1))
            y = int((1 - (v - ymin) / (ymax - ymin)) * (height - 1))
            y = max(0, min(height-1, y))
            x = max(0, min(width-1, x))
            canvas[y][x] = sym

    # 打印
    for i, row in enumerate(canvas):
        val = ymax - (ymax - ymin) * i / (height - 1)
        print(f'{val:5.3f} |{"".join(row)}|')
    print(f'      +{"-"*width}+')
    print(f'       {xmin:<10} {"step":^{width-20}} {xmax:>10}')
    print()
    for sym, label in zip(colors, labels):
        print(f'  {sym} = {label}')

print("=" * 85)
print("Loss 曲线对比（移动平均 window=10）")
print("=" * 85)

if data1 and data2:
    ascii_plot(
        [data1, data2],
        ['lr=5e-5 (旧)', 'lr=2e-4 (新)'],
        width=75, height=20
    )
elif data2:
    ascii_plot([data2], ['lr=2e-4 (新)'], width=75, height=20)

# 数值统计
print("\n数值统计：")
for data, label in [(data1, 'lr=5e-5'), (data2, 'lr=2e-4')]:
    if not data: continue
    steps = [s for s,_ in data]
    vals = [v for _,v in data]
    ma = moving_avg(data, 10)
    print(f"\n{label}:")
    print(f"  step范围: {steps[0]} → {steps[-1]}  ({len(steps)} 个 effective steps)")
    print(f"  起始均值: {ma[0]:.4f}")
    print(f"  当前均值: {ma[-1]:.4f}")
    print(f"  总下降:   {(ma[0]-ma[-1])/ma[0]*100:.1f}%")
    print(f"  最低点:   {min(vals):.4f} (step {steps[vals.index(min(vals))]})")
