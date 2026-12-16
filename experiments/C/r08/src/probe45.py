import csv,json,statistics as st,inspect
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import round5 as r

@torch.inference_mode()
def main():
    torch.set_num_threads(min(4,torch.get_num_threads()))
    for j in (4,5):
        d=Path(f'runs/r{j}')
        m=json.loads((d/'metrics.json').read_text())
        rows=[a for a in csv.DictReader((d/'train_log.csv').open()) if a.get('tta_acc')]
        print('ROUND',j,'selected',m['selected_epoch'],'checks',len(rows),'config',m['config'])
        keys=['lr','cutmix_p','aug_acc','clean_acc','tta_acc','tta_nll','flip_disagree']
        print('epoch',*keys)
        for a in rows:
            if int(a['epoch']) in (250,270,275,280,285,290,295,300,m['selected_epoch']):
                print(a['epoch'],*[round(float(a[k]),5) if a.get(k) else '-' for k in keys])
        for k in ('tta_acc','tta_nll','flip_disagree'):
            v=[float(a[k]) for a in rows[-5:]]
            print('last5',k,'median/min/max',*[round(z,5) for z in (st.median(v),min(v),max(v))])
    print(inspect.getsource(r.diagnostics),inspect.getsource(r.compile_net))
    models=[r.load_teacher(f'runs/r{j}/ema.pt').to(memory_format=torch.channels_last) for j in (4,5)]
    snapshots=[{k:b.clone() for k,b in net.named_buffers()} for net in models]
    assert all(not net.training and not any(p.requires_grad for p in net.parameters()) for net in models)
    data=np.load('/data/preview.npz')
    x=torch.from_numpy(data['images']).permute(0,3,1,2).float()/255
    y=torch.from_numpy(data['labels']).long()
    mean=torch.tensor(r.MEAN).view(1,3,1,1)
    std=torch.tensor(r.STD).view(1,3,1,1)
    x=(x-mean)/std
    padded=F.pad(x,(4,4,4,4),mode='reflect')
    torch.manual_seed(2026)
    batches=[]
    for repeat in range(4):
        for ids in torch.randperm(len(y)).split(125):
            xb,soft,plain=r.strong_batch(padded,ids,y[ids],mean,std,16,0.5)
            assert torch.allclose(soft.sum(1),torch.ones(len(ids))) and (soft>=0).all()
            logits=[net(xb).float() for net in models]
            assert all(z.shape==(len(ids),100) and torch.isfinite(z).all() for z in logits)
            batches.append((soft,plain,*logits))
    soft,plain,z4,z5=[torch.cat(t) for t in zip(*batches)]
    print('PREVIEW ONLY: repeated training-like views, not independent validation. CutMix support means either source class.')
    for name,mask in [('Cutout',plain),('CutMix',~plain),('CutMix balanced',(~plain)&(soft.max(1).values<=0.75))]:
        s=soft[mask]; support=s>0
        print(name,len(s))
        hit=[];pred=[];probs=[]
        for j,z in [(4,z4[mask]),(5,z5[mask])]:
            p=z.softmax(1); q=(z/2).softmax(1); c,a=p.max(1)
            h=support.gather(1,a[:,None]).flatten()
            hit.append(h);pred.append(a);probs.append(q)
            vals={'top1_vs_label_or_area':(a==s.argmax(1)).float().mean(),'outside_support':(~h).float().mean(),'confidence':c.mean(),'conf_outside':c[~h].mean(),'support_p1':(p*support).sum(1).mean(),'support_p2':(q*support).sum(1).mean(),'CE_label_or_area':-(s*z.log_softmax(1)).sum(1).mean(),'entropy_T2':-(q*(z/2).log_softmax(1)).sum(1).mean()}
            print('R',j,{k:round(float(v),5) for k,v in vals.items()})
        w=int((~hit[0]&hit[1]).sum());l=int((hit[0]&~hit[1]).sum())
        print('R5 vs R4', 'W/L' if name=='Cutout' else 'outside_to_inside/inside_to_outside',w,l,'disagree',round(float((pred[0]!=pred[1]).float().mean()),5),'TV_T2',round(float((probs[0]-probs[1]).abs().sum(1).mean()/2),5))
    for net,before in zip(models,snapshots):
        assert all(torch.equal(before[k],b) for k,b in net.named_buffers())
    print('Frozen teacher buffers unchanged')

if __name__=='__main__':
    main()
