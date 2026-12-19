"""Generate the Turkish time/quality comparison from the replay CSVs."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out=Path(sys.argv[1])
d=pd.read_csv(out/'pvv.csv').set_index('mask')
t=pd.read_csv(out/'decisions.csv')
front=d.query('frontier==1').sort_values('seconds')
front.to_csv(out/'frontier.csv')
a=t[t['mask'].isin([145,186,223,255])].copy()
a['hits']=(a.gold1==a.pvv1).astype(int)+(a.gold2==a.pvv2).astype(int)
scores=a.pivot(index='id',columns='mask',values='hits')/2
for m in [145,186,223]:
    delta=(scores[m]-scores[255]).values
    print(m, np.percentile(np.random.default_rng(42).choice(delta,(10000,100)).mean(1),[2.5,97.5]))

fig=plt.figure(figsize=(12,7))
ax=fig.add_axes([.084,.2,.864,.61])
ink='#17324a'
teal='#007f77'
fig.text(.065,.92,'WOS  /  QWEN2.5-14B     •     100 BELGE     •     255 KOMBİNASYON',fontsize=11,color=teal,weight='bold')
fig.text(.065,.85,'Üç stratejiyle 9,1 dakikada %63 Micro-F1',fontsize=21,color=ink,weight='bold')
ax.set_xscale('log')
ax.set_xlim(.78,135)
ax.set_ylim(min(d.micro)*100-1,68)
ax.scatter(d.seconds/60,d.micro*100,s=26,c='#9aafbd',alpha=.72,edgecolors='none')
ax.plot(front.seconds/60,front.micro*100,'o-',color=teal,lw=1.6,ms=5)
ax.axhline(62.5,color='#c46b33',ls='--',alpha=.75)
for k,lab,offset in [(17,'İki strateji · %61,65',(-54,-32)),(145,'Öneri · %63',(-42,13)),(186,'En yüksek · %65',(-104,7)),(255,'HiEPS · %62,5',(-43,-58))]:
    row=d.loc[k]
    xy=row.seconds/60,row.micro*100
    ax.scatter(*xy,s=76,color=teal if k!=255 else '#c46b33',edgecolor='white',zorder=5)
    ax.annotate(lab,xy,xytext=offset,textcoords='offset points',color=ink,fontsize=10,weight='bold',bbox=dict(fc='white',ec='none',alpha=.92,pad=2),arrowprops=dict(arrowstyle='-',color=ink))
ticks=[1,2,5,10,20,40,60,100]
ax.set_xticks(ticks,list(map(str,ticks)))
ax.minorticks_off()
ax.set_xlabel('100 belge için toplam üretim süresi (dakika, logaritmik ölçek)',color=ink,labelpad=9)
ax.set_ylabel('Micro-F1 (%)',color=ink)
ax.grid(alpha=.18)
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
fig.text(.065,.047,'Yeşil çizgi maliyet ve başarı açısından baskın seçenekleri gösterir. Süreler kayıtlı A100 çağrılarının toplamıdır.',fontsize=10,color=ink)
fig.savefig(out/'pareto.png',dpi=165)
