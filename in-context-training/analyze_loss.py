import sys, re
from collections import defaultdict

step_losses = defaultdict(list)
with open("/nvmedata/workspace2/users/hxh/LTX-2/preprocess_and_train.log") as f:
    for line in f:
        m = re.search(r'Step (\d+)/\d+ - Loss: ([\d.]+)', line)
        if m:
            step, loss = int(m.group(1)), float(m.group(2))
            step_losses[step].append(loss)

steps = sorted(step_losses.keys())
step_avgs = [(s, sum(step_losses[s])/len(step_losses[s])) for s in steps]

print("每个 effective step 的平均 loss（4个样本平均）：")
print(f"{'step':>6} | {'avg_loss':>8} | {'趋势':>8}")
print("-" * 35)
for i, (s, avg) in enumerate(step_avgs):
    if i == 0:
        trend = "  --"
    else:
        prev = step_avgs[i-1][1]
        delta = (avg - prev) / prev * 100
        trend = f"↓{abs(delta):.1f}%" if delta < 0 else f"↑{abs(delta):.1f}%"
    print(f"{s:>6} | {avg:>8.4f} | {trend:>8}")

if len(step_avgs) >= 2:
    first, last = step_avgs[0][1], step_avgs[-1][1]
    print(f"\n总体: {first:.4f} → {last:.4f}，下降 {(first-last)/first*100:.1f}%")
    # 线性回归判断趋势
    n = len(step_avgs)
    xs = [s for s,_ in step_avgs]
    ys = [l for _,l in step_avgs]
    xm, ym = sum(xs)/n, sum(ys)/n
    slope = sum((x-xm)*(y-ym) for x,y in zip(xs,ys)) / sum((x-xm)**2 for x in xs)
    print(f"线性趋势斜率: {slope:.6f}/step ({'下降' if slope < 0 else '上升'}中)")
