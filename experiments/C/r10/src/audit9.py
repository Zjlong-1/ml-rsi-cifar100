import csv, json, statistics, hashlib
from pathlib import Path

def read(r,name):
    return (Path('runs')/f'r{r}'/name).read_text()

def fmt(x):
    return f'{float(x):.5g}'

for r in (5,8):
    m=json.loads(read(r,'metrics.json'))
    rows=list(csv.DictReader(read(r,'train_log.csv').splitlines()))
    print('ROUND',r,'selected',m['selected_epoch'],'seconds',m['train_seconds'],'split',hashlib.sha256(read(r,'val_ids.json').encode()).hexdigest()[:16])
    keys=[k for k,v in rows[-1].items() if v and k not in ('unmixed_count','epoch')]
    print('epoch',*keys)
    for row in rows:
        if int(row['epoch']) in (150,200,240,260,265,270,275,280,285,290,295,300):
            print(row['epoch'],*[fmt(row[k]) if row[k] else '-' for k in keys])
    tail=rows[-21::5]
    for stat in (min,statistics.median,max):
        print(stat.__name__,*[fmt(stat([float(row[k]) for row in tail])) for k in keys])
    if r==5:
        config=m['config']
    else:
        print('config differences',[(k,config.get(k),v) for k,v in m['config'].items() if v!=config.get(k)])
print('R8 paired',json.dumps(json.loads(read(8,'paired.json')),separators=(',',':')))
print('R7 metrics',json.dumps(json.loads(read(7,'metrics.json')),separators=(',',':')))
