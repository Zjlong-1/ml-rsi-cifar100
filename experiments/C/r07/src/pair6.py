import torch


@torch.no_grad()
def paired_targets(r4, r5, x, temperature):
    q4 = (r4(x).float() / temperature).softmax(1)
    q5 = (r5(x).float() / temperature).softmax(1)
    return q4, q5, (q4 + q5) * 0.5


def frozen_snapshot(model):
    assert not any(m.training for m in model.modules())
    assert not any(p.requires_grad for p in model.parameters())
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def check_frozen(model, snapshot):
    assert not any(m.training for m in model.modules())
    assert not any(p.requires_grad or p.grad is not None for p in model.parameters())
    state = model.state_dict()
    assert state.keys() == snapshot.keys()
    for k, v in state.items():
        if not torch.equal(v.detach().cpu(), snapshot[k]):
            raise RuntimeError('Frozen teacher changed: ' + k)


class TargetLog:
    # CutMix hits refer to either source label, not semantic correctness.
    names = ('r4_hit','r5_hit','pair_hit','student_hit',
             'r4_conf_t2','r5_conf_t2','pair_conf_t2','student_conf_t2',
             'r4_area','r5_area','pair_area','student_area',
             'teacher_disagree','gain4','loss4','gain5','loss5')

    def __init__(self, device):
        self.sums = torch.zeros(2, len(self.names) + 1, device=device)

    @torch.no_grad()
    def update(self, plain, soft, qs, student, temperature):
        probs = torch.stack((*qs, (student.float() / temperature).softmax(1)), 1)
        conf, pred = probs.max(2)
        hit = soft.gather(1, pred) > 0
        area = pred == soft.argmax(1, keepdim=True)
        h4, h5, hp, _ = hit.unbind(1)
        extra = torch.stack((pred[:,0] != pred[:,1], hp & ~h4, ~hp & h4,
                             hp & ~h5, ~hp & h5), 1)
        data = torch.cat((torch.ones_like(conf[:,:1]), hit.float(), conf,
                          area.float(), extra.float()), 1)
        plain = plain.reshape(-1, 1).bool()
        self.sums[0].add_((data * plain).sum(0))
        self.sums[1].add_((data * ~plain).sum(0))

    def summary(self):
        result = {}
        for group, values in zip(('cutout','mix'), self.sums.cpu().tolist()):
            n = int(values[0])
            result[group + '_n'] = n
            for name, value in zip(self.names, values[1:]):
                result[group + '_' + name] = (int(value) if name.startswith(('gain','loss'))
                                               else value / n if n else None)
        return result


@torch.no_grad()
def paired_counts(candidate, reference, labels, prefix):
    good = candidate.argmax(1) == labels
    old = reference.argmax(1) == labels
    wins = int((good & ~old).sum().item())
    losses = int((~good & old).sum().item())
    return {prefix + '_W': wins, prefix + '_L': losses,
            prefix + '_net_pp': 100.0 * (wins - losses) / len(labels)}
