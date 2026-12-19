"""Render the pilot comparison with matplotlib."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

with Path(__file__).with_name('hypotheses.csv').open() as f:
    rows = list(csv.DictReader(f))
fig, (left,right) = plt.subplots(1,2,figsize=(10,5.3),sharey=True)
fig.subplots_adjust(left=.21,right=.96,bottom=.16,top=.78,wspace=.1)
fig.text(.05,.91,'WOS   /   100 documents     •     Qwen2.5-14B',weight='bold',fontsize=16)
fig.text(.05,.845,'Path-valid voting   |   Cached A100 generations   |   Five-fold evaluation for learned rules',color='#475569')
for ax,key,title,scale,limits in [(left,'micro','Micro-F1 (%)',100,(57,65)),(right,'seconds','Generation time (minutes)',1/60,(0,113))]:
    ax.set_title(title,loc='left',fontsize=11)
    ax.set_xlim(*limits)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.grid(axis='x',color='#e2e8f0')
    ax.set_axisbelow(True)
    for i,r in enumerate(rows):
        value=float(r[key])*scale
        color='#0e806c' if i in (1,2,3) else '#253652' if i==0 else '#687da0'
        if key=='micro':
            ax.plot(value,i,'o',color=color)
        else:
            ax.barh(i,value,height=.55,color=color)
        ax.text(value+(0.25 if key=='micro' else 2),i,f'{value:.2f}',va='center',fontsize=9)
left.set_yticks(range(len(rows)),[r['method'] for r in rows])
left.invert_yaxis()
left.axvline(61.5,color='#b45309',linestyle='--',linewidth=1)
fig.text(.05,.04,'Dashed line = 1 percentage point below Original. Times exclude training and orchestration.',fontsize=9,color='#475569')
fig.savefig(Path(__file__).with_name('hypotheses.png'),dpi=165)
