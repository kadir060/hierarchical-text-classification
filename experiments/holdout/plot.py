"""Create the report figure from published aggregate tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).parent


def means(name):
    with (root/(name+'.csv')).open() as f:
        return [r for r in csv.DictReader(f) if r['dataset']=='mean']


def main():
    data = {r['method']: r for r in means('comparison')}
    ci = {r['method']: r for r in means('contrasts') if r['reference']=='Full'}
    fig, (ax, cost) = plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    ax.axvline(0,color='#9aabb7',ls='--')
    for i,m in enumerate(['212','214','SS','AP','AP tuned']):
        r = data[m]
        ax.hlines(i,float(ci[m]['lo']),float(ci[m]['hi']),color='#196b80',lw=2)
        ax.scatter(float(r['pilot_delta_pp']),i,c='#d57823',marker='D',label='Pilot' if not i else None)
        ax.scatter(float(r['delta_pp']),i,c='#196b80',label='Holdout' if not i else None)
        cost.barh(i,float(r['minutes']),color='#196b80',height=.54)
        cost.text(float(r['minutes'])+5,i,f"{float(r['minutes']):.1f} min   (−{float(r['saved_pct']):.1f}%)",va='center')
    ax.set(yticks=range(5),yticklabels=['212','214','HiEPS-SS','AP original','AP tuned'],
           xlabel='Micro-F1 difference vs Full (percentage points)',ylim=(-.6,5.25),title='Mean score across six datasets')
    ax.legend(loc='upper left',ncol=2,frameon=False)
    cost.axvline(float(data['Full']['minutes']),ls='--',color='#905119')
    cost.text(350,4.8,'Full   352.3 min',ha='right',color='#905119')
    cost.set(xlim=(0,372),ylim=ax.get_ylim(),yticks=[],xlabel='Minutes of generation',title='Holdout replay cost')
    for a in (ax,cost):
        a.spines[['right','top','left']].set_visible(False)
        a.tick_params(axis='y',length=0)
    fig.suptitle('HiEPS V4   /   600 holdout examples   •   Paired 95% intervals for holdout differences')
    fig.savefig(root/'comparison.png',dpi=155)


if __name__=='__main__':
    main()
