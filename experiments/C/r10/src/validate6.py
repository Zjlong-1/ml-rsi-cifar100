"""Paired diagnostics on the common held-out split. No selection on teacher statistics."""
import torch
import torch.nn.functional as F
from pair6 import paired_counts


@torch.no_grad()
def teacher_report(z4, z5, labels, temperature):
    report = {}
    for view, a, b in [('orig', z4[0], z5[0]),
                       ('tta', (z4[0]+z4[1])*0.5, (z5[0]+z5[1])*0.5)]:
        a, b = a.float(), b.float()
        qa, qb = [(z / temperature).softmax(1) for z in (a, b)]
        mix = (qa + qb) * 0.5
        assert torch.isfinite(mix).all() and torch.allclose(mix.sum(1), torch.ones_like(mix[:,0]), atol=1e-5)
        result = {}
        for name, q in [('r4',qa), ('r5',qb), ('pair',mix)]:
            result[name+'_acc'] = (q.argmax(1)==labels).float().mean().item()
            result[name+'_nll_T'] = F.nll_loss(q.clamp_min(1e-30).log(),labels).item()
            result[name+'_conf_T'] = q.amax(1).mean().item()
        result['disagree'] = (a.argmax(1)!=b.argmax(1)).float().mean().item()
        result.update(paired_counts(b,a,labels,'r5_vs_r4'))
        result.update(paired_counts(mix,a,labels,'pair_vs_r4'))
        result.update(paired_counts(mix,b,labels,'pair_vs_r5'))
        report[view] = result
    return report


@torch.no_grad()
def student_report(clean, orig, mirror, ty, vy, parent_tta):
    tta = (orig+mirror)*0.5
    out = {}
    for name,z,y in [('clean',clean,ty), ('val',orig,vy), ('tta',tta,vy)]:
        out[name+'_acc'] = (z.argmax(1)==y).float().mean().item()
        out[name+'_nll'] = F.cross_entropy(z.float(),y).item()
    out['flip_disagree'] = (orig.argmax(1)!=mirror.argmax(1)).float().mean().item()
    out.update(paired_counts(tta,parent_tta,vy,'vs_r5'))
    out.update(paired_counts(tta,orig,vy,'tta_vs_orig'))
    return out
