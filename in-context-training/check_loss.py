import re
from collections import defaultdict

sd = defaultdict(list)
with open('/nvmedata/workspace2/users/hxh/LTX-2/preprocess_and_train_lr2e4.log') as f:
    for line in f:
        m = re.search(r'Step (\d+)/\d+ - Loss: ([\d.]+)', line)
        if m: sd[int(m.group(1))].append(float(m.group(2)))

steps = sorted(sd)
avgs = [(s, sum(sd[s])/len(sd[s])) for s in steps]

seg = defaultdict(list)
for s,v in avgs: seg[(s//500)*500].append(v)

print('每500步段均值:')
vals = []
for k in sorted(seg):
    avg = sum(seg[k])/len(seg[k])
    vals.append((k, avg))
    print(f'  step {k:4d}-{k+499}: {avg:.4f}')

first_half = [v for _,v in vals[:len(vals)//2]]
second_half = [v for _,v in vals[len(vals)//2:]]
fh = sum(first_half)/len(first_half)
sh = sum(second_half)/len(second_half)
print(f'\n前半段均值: {fh:.4f}  后半段均值: {sh:.4f}')
print(f'变化: {(fh-sh)/fh*100:+.1f}%  (正=下降=好 负=上升=坏)')
print(f'历史最低: {min(v for _,v in avgs):.4f} @ step {steps[[v for _,v in avgs].index(min(v for _,v in avgs))]}')
