"""Draw the manuscript workflow and research figures from saved GTEx analysis outputs."""
from pathlib import Path
import json
import os
import sys
import re

PAPER=Path(__file__).resolve().parents[1]
FIG=PAPER/'figures'
FIG.mkdir(exist_ok=True)
(PAPER / 'supplement').mkdir(exist_ok=True)
D=PAPER.parent/'src/processed'
sys.path.insert(0,str(PAPER/'extended_analysis'))
os.environ.setdefault('MPLCONFIGDIR',str(PAPER/'analysis/mplconfig'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import rankdata, zscore
from sklearn.decomposition import PCA
from common import load, design
from figures import scores, modules

ink,blue,orange,teal,grid='#172F43','#215886','#AD4725','#087562','#DBE3E8'
mpl.rcParams.update({'font.family':['Times New Roman','DejaVu Serif'],'font.size':11,
    'axes.labelsize':11,'axes.titlesize':12,'axes.titlepad':9,
    'axes.axisbelow':True,'axes.spines.top':False,'axes.spines.right':False,
    'mathtext.fontset':'stix','axes.grid':False,'legend.frameon':False})
def finish(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=340,facecolor='white')
    plt.close(fig)

def workflow():
    fig,ax=plt.subplots(figsize=(7.7,3.18))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,100),ylim=(0,100))
    ax.axis('off')
    for i,(title,body) in enumerate([
        ('GTEx skeletal muscle','803 samples\n17,224 filtered genes'),
        ('Adjust expression','Fit four covariates\nSelect 5,000 variable genes'),
        ('Build networks','Pearson and Spearman\nAbsolute correlation ≥ 0.65')]):
        x=1+35*i
        ax.add_patch(Rectangle((x,65),28,33,fc='#edf3f7',ec='#bccfda',lw=.7))
        ax.text(x+14,90,title,ha='center',va='center',weight='bold',size=11.4)
        ax.text(x+14,76,body,ha='center',va='center',size=10.4)
        if i<2:ax.annotate('',xy=(x+35,81),xytext=(x+28,81),arrowprops=dict(arrowstyle='-|>',lw=1.3,color=blue))
    ax.plot([85,85,15],[65,56,56],lw=1,color=blue)
    for i,(title,lines) in enumerate([
        ('Sample stability','Split the cohort 100 times.\nCompare edges and modules\nacross paired halves.'),
        ('Biological context','Test GO enrichment.\nCompare marker scores\nacross recorded batches.'),
        ('Model sensitivity','Add age, RNA integrity\nand ischemic time. Rebuild\nthe full Pearson network.')]):
        x=1+35*i
        ax.annotate('',xy=(x+14,45),xytext=(x+14,57),arrowprops=dict(arrowstyle='-|>',lw=1.1,color=blue))
        ax.add_patch(Rectangle((x,1),28,42,fc='#f2f7f6',ec='none'))
        ax.plot([x,x+28],[43,43],lw=1.7,color=teal)
        ax.text(x+14,35,title,ha='center',va='center',weight='bold',color=teal,size=11.6)
        ax.text(x+14,16,lines,ha='center',va='center',size=10.4,linespacing=1.22)
    finish(fig,'00_workflow')

def expression_plots():
    raw,locked,members,meta,_=load()
    expr=pd.read_parquet(D/'muscle_logcpm_filtered.parquet')
    y=expr.T.to_numpy(dtype=float)
    design_matrix=design(meta,False).to_numpy()
    adj=y-design_matrix@np.linalg.lstsq(design_matrix,y,rcond=None)[0]+y.mean(axis=0)
    assert np.allclose(adj[:,expr.index.get_indexer(locked.index)],locked.to_numpy().T)
    ref=json.loads((D/'eda_summary.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(7.65,3.22),layout='constrained')
    for ax,data,key,title in zip(axes,[y,adj],['before','after'],['A   Before adjustment','B   After adjustment']):
        pca=PCA(n_components=10,svd_solver='randomized',random_state=42)
        xy=pca.fit_transform(data)
        var=pca.explained_variance_ratio_
        assert np.allclose(var[:3],ref['pca_'+key+'_correction']['variance_explained_first_3'],atol=1e-6)
        for code,cat,col in [(0,'Female',orange),(1,'Male',blue)]:
            pts=xy[meta.SEX==code]
            ax.scatter(*pts[:,:2].T,s=8,c=col,alpha=.53,label=cat,lw=0)
        ax.set(xlabel=f'PC1 ({var[0]:.1%})',ylabel=f'PC2 ({var[1]:.1%})')
        ax.set_title(title,loc='left')
        ax.grid(color=grid,lw=.5)
    axes[0].legend(loc='upper right',fontsize=10,markerscale=1.8,handletextpad=.1)
    finish(fig,'01_dataset_pca')
    cor=np.corrcoef(locked.to_numpy().T)
    pairs=cor[np.triu_indices(len(cor),1)]
    fig,a=plt.subplots(1,3,figsize=(7.65,2.47),layout='constrained')
    for ax,title in zip(a,['A   Expression','B   Per sample','C   Sample pairs']):
        ax.set_title(title,loc='left')
        ax.grid(axis='y',color=grid,lw=.55)
        ax.yaxis.set_major_formatter(mpl.ticker.EngFormatter(sep=''))
    a[0].hist(y.ravel(),bins=70,color=blue)
    a[0].set(xlabel='log1p(CPM)',ylabel='Observations')
    a[1].hist([y.mean(axis=1),np.median(y,axis=1)],bins=25,color=[blue,orange],histtype='step',lw=1.4,label=['Mean','Median'])
    a[1].legend(fontsize=9,loc='upper left',handlelength=.9)
    a[1].set(xlabel='log1p(CPM)',ylabel='Samples')
    a[2].hist(pairs,bins=45,color=blue)
    a[2].axvline(np.median(pairs),c=orange,ls='--',lw=1.4)
    a[2].set(xlabel='Pearson r',ylabel='Pairs')
    finish(fig,'02_preprocessing_qc')
    fig,ax=plt.subplots(figsize=(7.65,3.6),layout='constrained')
    bins=np.linspace(-1,1,161)
    for method,x,c,count in [('Pearson',locked.to_numpy(),blue,23751),('Spearman',rankdata(locked.to_numpy(),axis=1),orange,14687)]:
        x=zscore(x,axis=1)
        h=np.zeros(160,dtype=int)
        retained=0
        for start in range(0,len(x),250):
            block=x[start:start+250]@x.T/x.shape[1]
            values=block[np.triu_indices(len(block),start+1,len(x))]
            h+=np.histogram(values,bins)[0]
            retained+=int((abs(values)>=.65).sum())
        assert retained==count and h.sum()==12497500
        ax.step((bins[:-1]+bins[1:])/2,np.where(h>0,h,np.nan),where='mid',c=c,lw=1.5,label=method)
    for val in [-.65,.65]:
        ax.axvline(val,c=ink,ls='--',lw=.9)
        ax.text(val+(.02 if val>0 else -.02),4e4,str(val),ha='left' if val>0 else 'right',size=10)
    ax.set(xlim=(-1,1),ylim=(.8,2e6),yscale='log',ylabel='Gene pairs per bin (log scale)',xlabel='Gene–gene correlation')
    ax.grid(axis='y',color=grid,lw=.55)
    ax.legend(loc='upper left',fontsize=10.5)
    finish(fig,'03_gene_correlation_distribution')

def stability():
    path=D/'stability'
    data=[pd.read_parquet(path/f) for f in ['stability_repeat_metrics.parquet','spearman/spearman_repeat_metrics.parquet']]
    fig,axes=plt.subplots(3,2,figsize=(7.65,6.08),layout='constrained')
    for ax,(col,title) in zip(axes.flat,[
            ('thresholded_edge_jaccard','A   Edge Jaccard'),('top_edge_overlap_fraction','B   Top-5,000 overlap'),
            ('shared_edge_weight_pearson_r','C   Shared-edge correlation'),('module_ari_all_genes_m0_as_label','D   Module ARI, all genes'),
            ('best_match_module_jaccard_macro','E   Best-match module Jaccard')]):
        vals=[m[col].dropna() for m in data]
        assert all(len(v)==100 for v in vals)
        b=ax.boxplot(vals,tick_labels=['Pearson','Spearman'],patch_artist=True,showfliers=False,widths=.45,
            medianprops={'color':'white','linewidth':1.4},boxprops={'lw':0})
        for j,(patch,color) in enumerate(zip(b['boxes'],[blue,orange])):
            patch.set_facecolor(color)
            ax.text(j+1.26,np.median(vals[j]),f'{np.median(vals[j]):.3f}',va='center',size=10,color=color,weight='bold')
        ax.set_title(title,loc='left')
        ax.set_xlim(.5,2.65)
        ax.grid(axis='y',color=grid,lw=.6)
        if col.startswith('shared'):ax.set(ylim=(.975,1),yticks=[.98,.99,1.])
        else:ax.set(ylim=(0,1),yticks=[0,.25,.5,.75,1])
    ax=axes.flat[-1]
    q=pd.read_parquet(path/'full_edge_frequency_by_strength.parquet')
    ax.bar(q.strength_bin,q.median_frequency,color=blue,width=.66)
    for i,v in enumerate(q.median_frequency):ax.text(i,v+.023,f'{v:.3f}',ha='center',size=9.4)
    ax.set(ylim=(0,1.22),yticks=[0,.5,1])
    ax.set_title('F   Pearson edge recurrence',loc='left')
    ax.grid(axis='y',color=grid,lw=.6)
    finish(fig,'03_stability_and_recurrence')

def heatmap():
    m=pd.read_parquet(D/'module_eigengene_correlations_louvain_res1.0.parquet').sort_index()
    ids=m.index
    x=m.loc[ids,ids].values
    size=pd.read_parquet(D/'module_membership_louvain_res1.0.parquet').module_id.value_counts()[ids]
    assert size.sum()==2255 and len(ids)==21
    fig=plt.figure(figsize=(7.7,5.25))
    a=fig.add_axes([.083,.17,.245,.747])
    b=fig.add_axes([.47,.17,.507,.747])
    a.set_title('A   Genes per module',loc='left')
    b.set_title('B   Eigengene correlations',loc='left')
    y=np.arange(len(ids))
    a.barh(y,size,color=[teal if k in ['M012','M015'] else blue for k in ids],height=.62)
    a.set(yticks=y,yticklabels=ids,xlim=(0,550),xticks=[0,200,400],ylim=(20.5,-.5))
    a.grid(axis='x',color=grid,lw=.55)
    a.tick_params(axis='y',length=0,labelsize=10)
    for i,s in enumerate(size):a.text(s+8,i,str(s),va='center',fontsize=9.5)
    cmap=LinearSegmentedColormap.from_list('r',[orange,'#f7dfca','#fcfcfc','#c3deee',blue])
    im=b.imshow(x,vmin=-1,vmax=1,cmap=cmap,interpolation='none',aspect='auto')
    b.set(xticks=y,xticklabels=[k[-2:] for k in ids],yticks=y,yticklabels=ids)
    b.tick_params(length=0,labelsize=9.5)
    b.set_xticks(y[:-1]+.5,minor=True)
    b.set_yticks(y[:-1]+.5,minor=True)
    b.grid(which='minor',color='white',lw=.5)
    b.tick_params(which='minor',length=0)
    for sp in b.spines.values():sp.set_visible(False)
    for i,j in [(3,5),(5,3)]:b.add_patch(Rectangle((j-.5,i-.5),1,1,fc='none',ec=ink,lw=1.4))
    cb=fig.colorbar(im,cax=fig.add_axes([.52,.061,.405,.022]),orientation='horizontal',ticks=[-1,-.5,0,.5,1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1,labelsize=10)
    finish(fig,'05_module_overview')

def neighborhood():
    edges=pd.read_parquet(D/'network_edges_pearson_abs0.65.parquet')
    genes=pd.read_parquet(D/'module_membership_louvain_res1.0.parquet').set_index('gene_id').symbol
    gene=genes[genes=='PES1'].index.item()
    sub=edges.loc[(edges.gene_1==gene)|(edges.gene_2==gene)]
    assert len(sub)==114
    top=sub.sort_values('r',key=abs,ascending=False,kind='stable').head(15)
    fig,ax=plt.subplots(figsize=(7.65,4.6))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(-1.49,1.49),ylim=(-1.24,1.24))
    ax.axis('off')
    for i,t in enumerate(top.itertuples()):
        angle=np.pi/2-2*np.pi*i/len(top)
        x,y=np.cos(angle),np.sin(angle)
        label=genes[t.gene_1 if t.gene_2==gene else t.gene_2]
        col=blue if t.r>=0 else orange
        ax.plot([0,x],[0,y],color=col,lw=1.25)
        ax.scatter(x,y,s=40,color=col,zorder=2)
        ax.text(x*1.095,y*1.115,label,ha='center' if i==0 else ('left' if x>0 else 'right'),
                va='center',weight='bold',size=10.9)
        ax.text(x*.69,y*.69,f'{t.r:.3f}',ha='center',va='center',size=10.3,bbox=dict(facecolor='white',lw=0,pad=1))
    ax.text(0,0,'PES1',ha='center',va='center',weight='bold',size=12,color='white',
            bbox=dict(boxstyle='circle,pad=.49',fc=teal,lw=0))
    finish(fig,'04_local_network_ego')

def go_plot():
    all_tests=pd.read_parquet(D/'method_comparison/module_enrichment_pearson_spearman.parquet')
    keep=(all_tests.library=='GO_BP') & all_tests.significant_global_both_methods.astype(bool) & (all_tests.overlap>=3)
    best=all_tests[keep].sort_values(['fdr_global_both_methods','term']).drop_duplicates(['method','module_id'])
    assert best.method.value_counts().to_dict()=={'Pearson':18,'Spearman':15}
    best.to_csv(PAPER/'supplement/leading_terms.csv',index=False,columns=['method','module_id','term','overlap','fdr_global_both_methods'])
    fig=plt.figure(figsize=(7.65,7.33))
    ax=fig.add_axes([.617,.087,.346,.866])
    y=0
    for method,col in [('Pearson',blue),('Spearman',orange)]:
        g=best[best.method==method]
        ax.text(-33.2,y,method,weight='bold',color=col,size=12.5,va='center')
        ax.text(-25.7,y,'Leading biological process',weight='bold',size=10.4,va='center')
        y+=1.2
        for k,r in enumerate(g.itertuples()):
            name=re.sub(r' \(GO:\d+\)$','',r.term)
            name=(name[0]+name[1:].lower()).replace('Nadp','NADP')
            for token in ['nadp','b cell']:name=name.replace(token,{'nadp':'NADP','b cell':'B cell'}[token])
            if k%2==0:ax.axhspan(y-.49,y+.49,xmin=-1.74,xmax=1,fc='#f1f5f8',ec='none',clip_on=False,zorder=-3)
            ax.text(-33.2,y,r.module_id,color=col,weight='bold',size=10,va='center')
            ax.text(-28,y,name,size=9.7,va='center')
            v=-np.log10(r.fdr_global_both_methods)
            ax.hlines(y,0,v,lw=1.25,color=col)
            ax.plot(v,y,'o',ms=4.8,c=col)
            y+=1
        y+=.85
    ax.set(xlim=(0,20),ylim=(y-1.1,-.85),yticks=[],xticks=[0,5,10,15,20],xlabel='−log₁₀ (adjusted P value)')
    ax.tick_params(axis='x',labelsize=10)
    ax.grid(axis='x',lw=.55,color=grid)
    ax.spines['left'].set_visible(False)
    finish(fig,'06_joint_fdr_go_bp')

if __name__=='__main__':
    workflow()
    expression_plots()
    stability()
    heatmap()
    neighborhood()
    go_plot()
    scores()
    modules()
