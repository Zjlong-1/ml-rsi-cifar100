import csv, statistics as s
from pathlib import Path
import torch
cpu=Path('/proc/cpuinfo')
if cpu.exists():
    info=cpu.read_text().split('\n\n')[0]
    print(next((l for l in info.splitlines() if 'model name' in l),''),[f for f in ('avx2','avx512f','avx512_bf16','amx_bf16') if f in info])
quota=Path('/sys/fs/cgroup/cpu.max')
print(torch.__version__,torch.get_num_threads(),quota.read_text().strip() if quota.exists() else '')
for r,best in [(5,295),(6,285)]:
    path=Path('runs')/f'r{r}'
    rows=list(csv.DictReader(open(path/'train_log.csv')))
    checks={int(x['epoch']):x for x in rows if x.get('tta_acc')}
    print('R',r,'MB',round((path/'model.ts').stat().st_size/2**20,2),'EMA', (path/'ema.pt').exists())
    for lo,hi in [(200,245),(250,270),(280,300)]:
        group=[x for e,x in checks.items() if lo<=e<=hi]
        acc=[100*float(x['tta_acc']) for x in group]
        print(lo,hi,*[round(t,4) for t in (s.median(acc),min(acc),max(acc),s.median(float(x['tta_nll']) for x in group))])
    for e in [270,275,best,300]:
        x=checks[e]
        print(e,*[round(float(x[k]),5) if x.get(k) else '-' for k in ('lr','cutmix_p','clean_acc','val_acc','tta_acc','tta_nll','flip_disagree','vs_r5_W','vs_r5_L')])
    if r==6:
        for kind in ('cutout','mix'):
            data=[x for x in rows if 250<=int(x['epoch'])<=270 and float(x[kind+'_n'] or 0)>0]
            def avg(key):
                return round(sum(float(x[kind+'_n'])*float(x[kind+'_'+key]) for x in data)/sum(float(x[kind+'_n']) for x in data),4)
            print(kind,*[[avg(m+'_'+k) for m in ('r4','r5','pair','student')] for k in ('hit','conf_t2')],avg('teacher_disagree'))
