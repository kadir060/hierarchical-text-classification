"""Render the V4 development trade-offs from the aggregate CSV files."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent


def mean_rows(name):
    with (ROOT / (name + '.csv')).open() as f:
        return [r for r in csv.DictReader(f) if r['dataset']=='mean']


def main():
    fig, (ax, ci) = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
    for a in (ax, ci):
        a.spines[['right','top']].set_visible(False)
        a.grid(alpha=.16)
        a.set_axisbelow(True)
    for static, color, label in [(True,'#4577a3','Static'),(False,'#d67630','Adaptive')]:
        group = [r for r in mean_rows('common') if r['key'].isdigit()==static]
        ax.scatter([float(r['seconds'])/60 for r in group],
                   [float(r['micro'])*100 for r in group],s=13,c=color,alpha=.55,label=label)
    front = mean_rows('frontier')
    ax.plot([float(r['seconds'])/60 for r in front],[float(r['micro'])*100 for r in front],
            'o-',color='#057565',ms=4,label='Frontier')
    rows = {r['method']:r for r in mean_rows('comparison')}
    for m in ('212','214','216','Full'):
        r = rows[m]
        x, y = float(r['minutes']), float(r['micro_pct'])
        ax.scatter(x,y,c='#122d40',s=22)
        ax.annotate(m,(x,y),xytext=(0,7),textcoords='offset points',ha='center')
    ax.set(xlabel='Recorded generation time (minutes)',ylabel='Mean Micro-F1 (%)',
           title='377 common configurations',ylim=(min(float(r['micro'])*100 for r in mean_rows('common'))-1,56))
    ax.legend(loc='lower right',frameon=False)
    ci.axvline(0,color='#566774',ls='--')
    for m in ('Parents','AP','Singles','216','A2','A3','AP tuned','212','SS','214'):
        r = rows[m]
        ci.hlines(m,float(r['lo']),float(r['hi']),color='#4577a3',lw=2)
        ci.scatter(float(r['delta_pp']),m,color='#057565',zorder=3)
    ci.set(title='Paired 95% bootstrap intervals',xlabel='Micro-F1 difference vs Full (percentage points)')
    fig.suptitle('HiEPS V4   /   Pilot only   •   100 documents per dataset',fontsize=14)
    fig.savefig(ROOT/'pareto.png',dpi=150)


if __name__=='__main__':
    main()
