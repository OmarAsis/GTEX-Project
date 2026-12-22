"""Render the two sensitivity figures directly from the result tables."""
import os
from common import OUT, BATCH, DATE, HERE
os.environ.setdefault('MPLCONFIGDIR', str(HERE.parent/'.mplcache'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.rcParams.update({'font.family':'Times New Roman', 'font.size':11,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.edgecolor':'#8997A2', 'axes.labelcolor':'#172F43',
                     'axes.titleweight':'bold','axes.titlesize':12,
                     'text.color':'#172F43', 'xtick.color':'#354C59','ytick.color':'#354C59'})
figdir = HERE.parent/'figures'
figdir.mkdir(exist_ok=True)
blue,orange,teal = '#215886','#AD4725','#087562'


def scores():
    sample = pd.read_csv(OUT/'sample_scores.csv').dropna(subset=[BATCH,DATE])
    results = pd.read_csv(OUT/'associations.csv').query('model=="adjusted"')
    fig, axes = plt.subplots(1,2,figsize=(7.6,3.25),sharey=True,layout='constrained')
    for ax,module,tissue,letter in zip(axes,['M015','M012'],['Pancreas','Esophagus'],'AB'):
        ax.set_title(f'{letter}   {module} and {tissue.lower()}',loc='left',pad=10)
        ax.grid(axis='y',color='#DBE3E8',lw=.6)
        ax.set_axisbelow(True)
        match = sample[tissue+'_'+BATCH+'_n']>0
        for flag,label,color,style in [(True,'Shared',blue,'-'),(False,'Other',orange,'--')]:
            y = sample.loc[match==flag,module]
            ax.ecdf(y, color=color,ls=style,lw=1.9,label=f'{label} (n = {len(y)})')
        ax.set(xlabel='Marker score',ylim=(-.02,1.04),xlim=(-1.2,9.5),xticks=[-1,0,2,4,6,8])
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1,decimals=0))
        ax.legend(frameon=False,loc='lower right',fontsize=10)
        assert match.sum()==results.query('tissue==@tissue and field==@BATCH').n_yes.item()
    axes[0].set_ylabel('Samples at or below score')
    fig.savefig(figdir/'08_marker_scores.png',dpi=340)
    plt.close(fig)


def modules():
    data = pd.read_csv(OUT/'module_matches.csv').query('model=="original"').reset_index(drop=True)
    fig,(left,right) = plt.subplots(1,2,figsize=(7.7,5.4),sharey=True,gridspec_kw={'width_ratios':[1.15,1]})
    fig.subplots_adjust(left=.18,right=.924,top=.88,bottom=.11,wspace=.18)
    y = np.arange(len(data))
    left.set_yticks(y,[f'{r.module} / {r.best}' for r in data.itertuples()],fontsize=9.5)
    left.set_ylim(len(data)-.5,-.5)
    for ax,title in zip([left,right],['A   Module size','B   Membership Jaccard']):
        ax.set_title(title,loc='left',pad=20)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#DEE6EB',lw=.6)
        for i in y:
            if i%2==0:
                ax.axhspan(i-.49,i+.49,fc='#f2f6f8',zorder=-1)
    left.hlines(y,data['size'],data.best_size,color='#798C9D',lw=1.3)
    left.scatter(data['size'],y,color=blue,s=24,label='Original',zorder=3)
    left.scatter(data.best_size,y,marker='|',s=85,linewidth=1.8,color=orange,label='Expanded',zorder=4)
    left.legend(ncol=2,frameon=False,loc='lower right',bbox_to_anchor=(1.08,1),fontsize=9,
                borderpad=0,columnspacing=.7,handletextpad=.1)
    left.set(xlim=(0,500),xlabel='Genes')
    right.set(xlim=(0,1.02),xticks=[0,.25,.5,.75,1],xlabel='Shared genes / union')
    right.barh(y,data.jaccard,height=.46,color=[teal if m in ['M012','M015'] else blue for m in data.module])
    for i,v in enumerate(data.jaccard):
        right.text(1.055,i,f'{v:.3f}',va='center',size=9)
    fig.savefig(figdir/'09_module_comparison.png',dpi=340)
    plt.close(fig)


if __name__=='__main__':
    scores()
    modules()
