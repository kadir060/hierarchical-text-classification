"""Run from results/interpress_e5 after preparing both lengths."""
from pathlib import Path
import csv
import numpy as np
from scipy.stats import spearmanr
from analyze import labels,clusters,tree
a,b=[np.load(Path(p)/'analysis.npz') for p in ('out','extended')]
idx=np.triu_indices(17,1)
print('Rank correlation:',spearmanr(a['s'][idx],b['s'][idx]).statistic)
ca,cb=clusters(a['z']),clusters(b['z'])
print('Shared internal clusters excluding root:',len(set(ca)&set(cb))-1)
print('Raw vs centered branches:',len(set(clusters(tree(b['raw']))) & set(cb))-1)
with open('comparison.csv','w',encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow(['Category','Nearest 256','Score 256','Nearest 512','Score 512','Nearest raw 512'])
    for i,label in enumerate(labels):
        values=[label]
        for data in (a,b):
            j=(data['s']-np.eye(17)*3)[i].argmax()
            values.extend([labels[j],round(float(data['s'][i,j]),3)])
        values.append(labels[(b['raw']-np.eye(17)*3)[i].argmax()])
        w.writerow(values)
        print(*values)
