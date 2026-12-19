"""Raw cosine baseline, centered cosine clustering and stratified bootstrap."""
from pathlib import Path
import csv,sys
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list, dendrogram, cut_tree
from scipy.spatial.distance import squareform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

labels=np.array(['Aktüel','Bilişim','Eğitim','Ekonomi','Gıda','İletişim','Kültür Sanat','Magazin','Sağlık','Savunma','Seyahat','Siyasi','Spor','Teknoloji','Ticaret','Turizm','Yaşam'])
def sim(x):
    x=x/np.linalg.norm(x,axis=-1,keepdims=True)
    return (x@x.swapaxes(-1,-2)).clip(-1,1)

def tree(s,ordered=False):
    return linkage(squareform(1-s,checks=False), method='average',optimal_ordering=ordered)

def clusters(z):
    members={i:frozenset([i]) for i in range(17)}
    for i,(a,b,*_) in enumerate(z):
        members[i+17]=members[int(a)]|members[int(b)]
    return [members[i] for i in range(17,33)]

def compute(root):
    x=np.load(root/'vectors.npy').reshape(17,500,384).astype(float)
    centers=x.mean(1)
    raw=sim(centers)
    s=sim(centers-centers.mean(0))
    z=tree(s,True)
    rng=np.random.default_rng(42)
    weights=rng.multinomial(500,np.full(500,1/500),size=(300,17))
    boots=np.stack([weights[:,i]@x[i]/500 for i in range(17)],axis=1)
    bs=sim(boots-boots.mean(1,keepdims=True))
    groups=[clusters(tree(m)) for m in bs]
    support=[sum(c in g for g in groups)/len(groups) for c in clusters(z)]
    nearest=(bs-3*np.eye(17)).argmax(2)
    for name,m in [('cosine',raw),('centered',s)]:
        with (root/(name+'.csv')).open('w',encoding='utf-8-sig') as f:
            w=csv.writer(f)
            w.writerow(['Kategori',*labels])
            for name2,r in zip(labels,m):
                w.writerow([name2,*np.round(r,6)])
    with (root/'pairs.csv').open('w',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['A','B','cosine','centered','p025','p975','A_nearest_B','B_nearest_A'])
        for i,j in sorted(zip(*np.triu_indices(17,1)),key=lambda ij:-s[ij]):
            w.writerow([labels[i],labels[j],*np.round([raw[i,j],s[i,j],*np.percentile(bs[:,i,j],[2.5,97.5]),(nearest[:,i]==j).mean(),(nearest[:,j]==i).mean()],5)])
    with (root/'branches.csv').open('w',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['categories','distance','support'])
        for c,r,p in zip(clusters(z),z,support):
            w.writerow([' + '.join(labels[sorted(c)]),round(r[2],5),round(p,4)])
    np.savez(root/'analysis.npz',raw=raw,s=s,z=z,support=support)
    print('Raw range',raw[np.triu_indices(17,1)].min(),raw[np.triu_indices(17,1)].max())
    for count in [6,7]:
        cuts=cut_tree(z,n_clusters=count).ravel()
        print(count,[' / '.join(labels[cuts==i]) for i in range(count)])

ink='#142d42'
def design(fig,heading,sub):
    fig.text(.055,.95,'INTERPRESS     /     8.500 HABER     •     17 KATEGORİ',size=11,color='#08796e',weight='bold')
    fig.text(.055,.893,heading,size=23,color=ink,weight='bold')
    fig.text(.055,.856,sub,size=12,color=ink)
def plot(root):
    dat=np.load(root/'analysis.npz')
    z=dat['z']
    order=leaves_list(z)
    for key in ['s','raw']:
        centered=key=='s'
        m=dat[key][np.ix_(order,order)]
        fig=plt.figure(figsize=(13,13))
        design(fig,'Kategori merkezlerinin benzerliği' if centered else 'Ham kosinüs benzerliği',
               'Genel ortalama çıkarıldı. Turkuaz pozitif, turuncu negatif benzerliği gösterir.' if centered else 'Her kategorinin 500 haberinden hesaplanan ortalama vektörler karşılaştırıldı.')
        ax=fig.add_axes([.16,.147,.71,.69])
        cmap=LinearSegmentedColormap.from_list('ct',['#b64b1f','#f6c797','#faf9f6','#87d2c3','#00675f'] if centered else ['#f6f6ef','#75cfbd','#00675f'])
        v=m[np.triu_indices(17,1)]
        norm=TwoSlopeNorm(0,vmin=-max(.1,-v.min()),vmax=v.max()) if centered else plt.Normalize(v.min(),v.max())
        masked=np.ma.masked_where(np.eye(17),m)
        cmap.set_bad('#e1e8ed')
        im=ax.imshow(masked,cmap=cmap,norm=norm)
        for i,j in np.ndindex(m.shape):
            rgb=cmap(norm(m[i,j]))[:3]
            color='white' if np.dot(rgb,[.3,.6,.1])<.53 else ink
            val=f'{m[i,j]:.2f}' if centered else f'{m[i,j]:.3f}'
            ax.text(j,i,val if i!=j else '—',ha='center',va='center',fontsize=8.7,color=color if i!=j else '#738594')
        ax.set_xticks(range(17),labels[order],rotation=48,ha='right')
        ax.set_yticks(range(17),labels[order])
        ax.tick_params(length=0,pad=7,labelsize=11,colors=ink)
        ax.spines[:].set_visible(False)
        fig.colorbar(im,cax=fig.add_axes([.89,.24,.015,.52]))
        fig.text(.055,.025,'multilingual-e5-small   •   Başlık ve haber girişi   /   Kategori sırası dendrogramdan alındı.',color=ink,size=11)
        fig.savefig(root/('heatmap.png' if centered else 'raw.png'),dpi=155)
        plt.close(fig)
    fig=plt.figure(figsize=(13,10))
    design(fig,'Haber kategorileri nasıl kümeleniyor?', 'Solda birleşen dallar daha yakın. Yüzdeler, aynı dalın 300 yeniden örneklemede görülme oranıdır.')
    ax=fig.add_axes([.17,.145,.75,.665])
    dendrogram(z,orientation='right',labels=list(labels),ax=ax,link_color_func=lambda i:'#08796e' if dat['support'][i-17]>=.8 else '#8ea2b2')
    ax.invert_yaxis()
    y={k:5+10*i for i,k in enumerate(order)}
    for i,(a,b,d,_) in enumerate(z):
        y[i+17]=(y[int(a)]+y[int(b)])/2
        if i!=15:
            ax.text(d,y[i+17],f"{dat['support'][i]*100:.0f}%",ha='center',va='center',color=ink,fontsize=10,bbox=dict(facecolor='white',edgecolor='none',pad=1))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,colors=ink,pad=8)
    ax.grid(axis='x',color='#e2e9eb')
    ax.set_axisbelow(True)
    ax.set_xlabel('Uzaklık (1 − merkezlenmiş kosinüs benzerliği)',labelpad=10,color=ink)
    fig.text(.055,.034,'Ortalama bağlantı (average linkage)   /   Turkuaz dallar en az %80 destek aldı. Destek, doğruluk ölçüsü değildir.',color=ink,size=11)
    fig.savefig(root/'dendrogram.png',dpi=155)
    plt.close(fig)

if __name__=='__main__':
    root=Path(sys.argv[1])
    compute(root)
    plot(root)
