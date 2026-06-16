import re
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

LOG = '/nvmedata/workspace2/users/hxh/LTX-2/preprocess_and_train_lr2e4.log'
OUT = '/nvmedata/workspace2/users/hxh/LTX-2/loss_curve_lr2e4.png'

# 解析 log
sd = defaultdict(list)
with open(LOG) as f:
    for line in f:
        m = re.search(r'Step (\d+)/\d+ - Loss: ([\d.]+)', line)
        if m:
            sd[int(m.group(1))].append(float(m.group(2)))

steps = sorted(sd)
step_avgs = [sum(sd[s])/len(sd[s]) for s in steps]

# 移动平均
def moving_avg(vals, w=10):
    result = []
    for i in range(len(vals)):
        c = vals[max(0, i-w+1):i+1]
        result.append(sum(c)/len(c))
    return result

smooth = moving_avg(step_avgs, w=10)

# 画图
fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor('#1e1e1e')
ax.set_facecolor('#1e1e1e')

# 原始点
ax.scatter(steps, step_avgs, color='#4fc3f7', alpha=0.35, s=15, label='Raw loss (per-step avg)', zorder=2)

# moving avg line
ax.plot(steps, smooth, color='#ff7043', linewidth=2.5, label='Moving avg (w=10)', zorder=3)

# min point annotation
min_val = min(step_avgs)
min_step = steps[step_avgs.index(min_val)]
ax.annotate(f'Min: {min_val:.4f}\n@ step {min_step}',
            xy=(min_step, min_val),
            xytext=(min_step + 50, min_val + 0.06),
            color='#ffeb3b',
            fontsize=10,
            arrowprops=dict(arrowstyle='->', color='#ffeb3b', lw=1.5),
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#333', edgecolor='#ffeb3b', alpha=0.8))

ax.set_xlabel('Training Step', color='white', fontsize=12)
ax.set_ylabel('Loss', color='white', fontsize=12)
drop = (smooth[0] - smooth[-1]) / smooth[0] * 100
ax.set_title(f'LTX-2 In-Context V2V Training Loss  (lr=2e-4, LoRA rank=64)\n'
             f'step {steps[0]}->{steps[-1]}  |  start: {smooth[0]:.4f}  ->  current: {smooth[-1]:.4f}  |  drop {drop:.1f}%',
             color='white', fontsize=12, pad=12)

ax.tick_params(colors='white')
ax.spines['bottom'].set_color('#555')
ax.spines['left'].set_color('#555')
ax.spines['top'].set_color('#333')
ax.spines['right'].set_color('#333')
ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
ax.grid(True, color='#333', linestyle='--', alpha=0.5)
ax.legend(facecolor='#2a2a2a', edgecolor='#555', labelcolor='white', fontsize=10)
ax.set_ylim(bottom=0)

plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches='tight', facecolor='#1e1e1e')
print(f'图片已保存: {OUT}')
