"""Render the checked-in aggregate reports without the original archive."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

here = Path(__file__).parent
with (here/'summary.csv').open() as stream:
    rows = [r for r in csv.DictReader(stream) if r['vote']=='path_valid']
with (here/'diagnostics.csv').open() as stream:
    calls = list(csv.DictReader(stream))
navy,teal,grey = '#16334a','#007d73','#60798b'
fig,(a,b) = plt.subplots(1,2,figsize=(11,4.6),gridspec_kw={'width_ratios':[1,1.5]})
fig.subplots_adjust(left=.07,right=.98,bottom=.24,top=.78,wspace=.35)
fig.text(.04,.91,'WOS 100   /   Flatten All output length and ensemble cost',size=16,weight='bold',color=navy)
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,colors=navy,labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e5ebf0')
a.scatter([int(c['output_tokens']) for c in calls],[float(c['seconds']) for c in calls],
          s=18,alpha=.55,color=teal)
a.set(xlabel='Output tokens per call',ylabel='Generation seconds')
a.set_title('Recorded calls  ·  r = 0.9998',loc='left',color=navy,fontsize=11)
for i,r in enumerate(rows):
    total = float(r['seconds'])/60
    flat = float(r['flat_seconds'])/60
    b.barh(i,total-flat,height=.57,color=navy)
    b.barh(i,flat,left=total-flat,height=.57,color=teal)
    b.text(total+1,i,f'{total:.1f}',va='center',color=navy,fontsize=9)
    b.text(126,i,f"{float(r['micro'])*100:.1f}%",ha='right',va='center',color=navy,weight='bold')
b.set_yticks(range(6),['Full','First 3','First 5','First 10','First 20','Omit'])
b.set(xlim=(0,128),xticks=range(0,101,20),xlabel='Total generation minutes')
b.invert_yaxis()
b.set_title('Other seven strategies + Flatten All',loc='left',color=navy,fontsize=11)
b.set_title('PVV Micro-F1',loc='right',color=navy,fontsize=10)
fig.text(.04,.04,'Teal = Flatten All. Prefix times are estimates. Scores use archived outputs and the original WOS voting rules.',color=grey,fontsize=10)
fig.savefig(here/'cost.png',dpi=160)
