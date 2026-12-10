import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
P=Path(__file__).parent;r=pd.read_csv(P/'metrics.csv'); out=P/'figures';out.mkdir(exist_ok=True)
settings=['ID','Generator OOD','Domain OOD']; keys=['ling','hash_word','hash_char','hash_word_all'];labels=['Linguistic','Word TF-IDF','Char TF-IDF','Linguistic + word']
s=r[(r.model=='L2')&r.features.isin(keys)].pivot_table(index='features',columns='setting',values='auc').loc[keys,settings];s.index=labels
fig,ax=plt.subplots(figsize=(9,4.8));s.plot.bar(ax=ax,rot=12);ax.set_ylim(.5,1);ax.set_ylabel('AUROC');ax.set_xlabel('');ax.set_title('Feature generalization (all holdouts)');ax.legend(loc='lower right');fig.tight_layout();fig.savefig(out/'13_character_features.png',dpi=180);plt.close(fig)
id=r[(r.setting=='ID')&(r.model=='L2')].set_index('features').auc; full=id['hash_all']; ab=pd.Series({'Style':full-id['hash_no_style'],'Lexical':full-id['hash_no_lex'],'Word':full-id['hash_no_word'],'Character':full-id['hash_word_all']})*100
fig,ax=plt.subplots(figsize=(7.3,4.2));ab.plot.bar(ax=ax,rot=0);ax.axhline(0,color='black',lw=.8);ax.set_ylabel('AUROC drop (percentage points)');ax.set_title('ID leave-one-feature-group-out ablation');ax.bar_label(ax.containers[0],fmt='%.2f',padding=3);ax.set_ylim(min(-.5,ab.min()-.4),ab.max()+.6);fig.tight_layout();fig.savefig(out/'14_full_id_ablation.png',dpi=180);plt.close(fig)
z=r[(r.setting=='ID')&(r.features=='hash_all')].set_index('model').loc[['L1','L2']]; fig,ax=plt.subplots(figsize=(6.4,4.3));pd.DataFrame({'AUROC':z.auc,'Fraction of nonzero coefficients':1-z.sparsity}).plot.bar(ax=ax,rot=0);ax.set_ylim(0,1.1);ax.set_xlabel('');ax.set_title('High-dimensional logistic regression');ax.legend(loc='upper left',bbox_to_anchor=(0,-.12));fig.tight_layout();fig.savefig(out/'15_high_dim_sparsity.png',dpi=180);plt.close(fig)
print(ab.to_string());print(z[['auc','sparsity']]);print('rows',len(r),'duplicates',r.duplicated(['setting','held','model','features']).sum())
