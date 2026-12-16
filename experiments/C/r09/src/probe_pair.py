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
    assert len(soft)==2000
    q4=(z4/2).softmax(1)
    q5=(z5/2).softmax(1)
    pair=(q4+q5)*0.5
    assert torch.isfinite(pair).all() and torch.allclose(pair.sum(1),torch.ones(len(pair)),atol=1e-6)
    print('Preview diagnostics only. Equal probability mixture at KD temperature 2. CutMix hits denote source support, not semantic correctness.')
    for name,mask in [('Cutout',plain),('CutMix',~plain),('balanced CutMix',(~plain)&(soft.max(1).values<=0.75))]:
        s=soft[mask]
        support=s>0
        hits=[]
        print(name,len(s))
        for label,q in [('R4',q4[mask]),('R5',q5[mask]),('pair',pair[mask])]:
            pred=q.argmax(1)
            h=support.gather(1,pred[:,None]).flatten()
            hits.append(h)
            mass=(q*support).sum(1)
            logq=q.clamp_min(1e-30).log()
            vals={'hits':int(h.sum()),'support_nll':-mass.clamp_min(1e-30).log().mean(),'label_ce_T2':-(s*logq).sum(1).mean(),'entropy':-(q*logq).sum(1).mean(),'label_top1':(pred==s.argmax(1)).float().mean(),'outside_conf':q.max(1).values[~h].mean()}
            print(label,{k:round(float(v),6) for k,v in vals.items()})
        for j in (0,1):
            w=int((~hits[j]&hits[2]).sum());l=int((hits[j]&~hits[2]).sum())
            print('pair vs R'+str(4+j),'W/L' if name=='Cutout' else 'support gains/losses',w,l,'net_pp',round(100*(w-l)/len(s),3))
        print('both miss',int((~hits[0]&~hits[1]).sum()),'both hit',int((hits[0]&hits[1]).sum()))
    for net,before in zip(models,snapshots):
        assert all(torch.equal(before[k],b) for k,b in net.named_buffers())
    print('Frozen teacher buffers unchanged')

if __name__=='__main__':
    main()
