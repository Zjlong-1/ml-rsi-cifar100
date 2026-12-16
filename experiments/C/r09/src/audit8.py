import csv,json,statistics,torch
from pathlib import Path
from se34 import make_net
from torch import nn

def curves():
    for r in (4,5,6):
        root=Path(f'runs/r{r}')
        m=json.loads((root/'metrics.json').read_text())
        rows=[a for a in csv.DictReader((root/'train_log.csv').open()) if a['tta_acc']]
        print('round',r,'selected',m['selected_epoch'],'config',m.get('config',{}))
        keys=['epoch','lr','cutmix_p','aug_acc','clean_acc','val_acc','tta_acc','tta_nll','flip_disagree','teacher_agree']
        keys=[k for k in keys if k in rows[0]]
        print(' '.join(keys))
        for a in rows:
            if int(a['epoch']) in {200,240,260,270,275,280,285,290,295,300,m['selected_epoch']}:
                print(' '.join(str(round(float(a[k]),5)) for k in keys))
        for k in ('val_acc','tta_acc','tta_nll'):
            v=[float(a[k]) for a in rows[-5:]]
            print(k,'last5 min/median/max',*[round(x,5) for x in (min(v),statistics.median(v),max(v))])
    m=json.loads(Path('runs/r7/metrics.json').read_text())
    print('round7',json.dumps({k:v for k,v in m.items() if len(str(v))<650},ensure_ascii=False)[:3500])

@torch.inference_mode()
def costs():
    torch.set_num_threads(2)
    net=make_net().eval()
    x=torch.randn(1,3,32,32)
    totals={}
    for i,block in enumerate(net):
        counts=[]
        def record(m,args,out):
            counts.append(out.numel()*m.weight[0].numel())
        hooks=[m.register_forward_hook(record) for m in block.modules() if isinstance(m,(nn.Conv2d,nn.Linear))]
        x=block(x)
        for h in hooks:h.remove()
        stage=x.shape[-1] if x.ndim==4 else 0
        group=totals.setdefault(stage,[0,0,0])
        group[0]+=sum(counts);group[1]+=sum(p.numel() for p in block.parameters());group[2]+=x.numel()
    total=sum(v[0] for v in totals.values())
    print('spatial, MMAC, percent, Mparams, output elements')
    for stage,(cost,p,n) in totals.items():print(stage,round(cost/1e6,2),round(100*cost/total,2),round(p/1e6,3),n)
    print('SE34 per view MMAC',round(total/1e6,2))
if __name__=='__main__':
    curves();costs()
