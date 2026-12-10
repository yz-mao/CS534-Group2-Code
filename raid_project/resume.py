import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import re,sys
from collections import Counter
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer,ENGLISH_STOP_WORDS
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score,accuracy_score,precision_score,recall_score,f1_score
from scipy.sparse import hstack,csr_matrix
P=Path(__file__).parent; d=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else P.parent/'raid_subset.csv'); d=d.dropna(subset=['generation','source_id']).copy(); d['norm']=d.generation.str.lower().str.replace(r'\s+',' ',regex=True).str.strip(); bad=d.groupby('norm').source_id.nunique(); d=d[~d.norm.isin(bad[bad>1].index)].drop_duplicates(['source_id','norm','model']).reset_index(drop=True); d['y']=(d.model!='human').astype(int)
S=['log_words','log_chars','sentence_mean','sentence_std','word_mean','uppercase','digits','comma','period','question','exclamation','newline','readability_proxy']; L=['log_vocab','type_token_ratio','stopword_rate','hapax_rate','bigram_repeat','trigram_repeat']
def extract(t):
 w=re.findall(r"\b[\w']+\b",t.lower()); n=max(1,len(w)); c=max(1,len(t)); co=Counter(w); s=[len(z.split()) for z in re.split(r'[.!?]+',t) if z.strip()] or [0]; a=np.mean([len(z) for z in w]) if w else 0
 def rep(k):
  g=list(zip(*(w[j:] for j in range(k)))); return 1-len(set(g))/len(g) if g else 0
 return [np.log1p(len(w)),np.log1p(len(t)),np.mean(s),np.std(s),a,sum(z.isupper() for z in t)/c,sum(z.isdigit() for z in t)/c,*[t.count(z)/c for z in [',','.','?','!','\n']],4.71*a+.5*np.mean(s)-21.43,np.log1p(len(co)),len(co)/n,sum(z in ENGLISH_STOP_WORDS for z in w)/n,sum(v==1 for v in co.values())/n,rep(2),rep(3)]
X=np.load(P/'ling_cache.npy') if (P/'ling_cache.npy').exists() else np.array([extract(t) for t in d.generation]); np.save(P/'ling_cache.npy',X); Y=d.y.to_numpy(); G=d.source_id.to_numpy(); M=d.model.to_numpy(); D=d.domain.to_numpy(); T=d.generation.to_numpy(); print('clean',len(d),flush=True)
rng=np.random.default_rng(42); testids=set()
for _,g in d.groupby('domain'):
 ids=g.source_id.unique(); testids.update(rng.choice(ids,int(len(ids)*.2),replace=False))
test=d.source_id.isin(testids).to_numpy(); a=np.flatnonzero(~test); b=np.flatnonzero(test); d[['id','source_id','domain','model','y']].assign(split=np.where(test,'test','train')).to_csv(P/'splits.csv',index=False)
def balance(a,seed):
 r=np.random.default_rng(seed); h=a[Y[a]==0]; m=a[Y[a]==1]; return r.permutation(np.r_[h,r.choice(m,len(h),False)])
K={'style':['style'],'lex':['lex'],'ling':['style','lex'],'word':['word'],'char':['char'],'tfidf':['word','char'],'all':['style','lex','word','char'],'no_style':['lex','word','char'],'no_lex':['style','word','char']}
def feat(a,b,keys):
 sc=StandardScaler().fit(X[a]); A=sc.transform(X[a]); B=sc.transform(X[b]); out={'style':(csr_matrix(A[:,:13]),csr_matrix(B[:,:13])),'lex':(csr_matrix(A[:,13:]),csr_matrix(B[:,13:]))}; names={'style':S,'lex':L}
 for k in ['word','char']:
  if k in keys:
   v=TfidfVectorizer(analyzer=k,ngram_range=(1,2) if k=='word' else (3,4),min_df=2,max_features=3000,sublinear_tf=True,dtype=np.float32); out[k]=(v.fit_transform(T[a]),v.transform(T[b])); names[k]=[k+':'+f for f in v.get_feature_names_out()]
 return out,names
def combine(o,n,k):
 return hstack([o[z][0] for z in K[k]],format='csr'),hstack([o[z][1] for z in K[k]],format='csr'),sum([n[z] for z in K[k]],[])
def clf(m,p):
 if m=='L2': return LogisticRegression(C=p,solver='liblinear',max_iter=500)
 if m=='L1': return LogisticRegression(C=p,penalty='l1',solver='liblinear',max_iter=500)
 if m=='RF': return RandomForestClassifier(n_estimators=40,max_depth=p,random_state=42,n_jobs=2)
 if m=='MLP': return MLPClassifier(hidden_layer_sizes=(32,),alpha=p,max_iter=150,random_state=42)
 if m=='NB': return GaussianNB(var_smoothing=p)
 if m=='None': return LogisticRegression(penalty=None,max_iter=500)
PARS={'L2':[.1,1,10],'L1':[.1,1,10],'RF':[8,None],'MLP':[.001,.01],'NB':[1e-9,1e-6],'None':[None]}
metric_frame=pd.read_csv(P/'metrics.csv'); metric_frame['model']=metric_frame['model'].fillna('None'); R=metric_frame.to_dict('records'); C=pd.read_csv(P/'coefficients.csv').to_dict('records'); pred=[]; done={(r['setting'],r['held'],r['model'],r['features']) for r in R}
def atomic_csv(frame,path,index=False):
 path=Path(path); tmp=path.with_name(f'.{path.stem}.{os.getpid()}.tmp{path.suffix}')
 try:
  frame.to_csv(tmp,index=index); os.replace(tmp,path)
 finally:
  if tmp.exists(): tmp.unlink()
def run(setting,held,a,b,configs):
 configs=[(m,k) for m,k in configs if (setting,held,m,k) not in done]
 if not configs: return
 assert not set(G[a])&set(G[b]); assert len(set(Y[b]))==2
 cv=StratifiedGroupKFold(5,shuffle=True,random_state=42); folds=[(balance(a[i],42+j),a[k]) for j,(i,k) in enumerate(cv.split(a,Y[a],G[a]))]; fit=balance(a,42); keys=set(sum([K[k] for m,k in configs],[])); vals={(m,k):{p:[] for p in PARS[m]} for m,k in configs}
 for aa,bb in folds:
  o,n=feat(aa,bb,keys)
  for m,k in configs:
   A,B,_=combine(o,n,k)
   if m=='NB': A,B=A.toarray(),B.toarray()
   for p in PARS[m]:
    model=clf(m,p); model.fit(A,Y[aa]); vals[m,k][p].append(roc_auc_score(Y[bb],model.predict_proba(B)[:,1]))
 o,n=feat(fit,b,keys)
 for m,k in configs:
  A,B,ns=combine(o,n,k); p=max(PARS[m],key=lambda p:np.mean(vals[m,k][p])); model=clf(m,p)
  if m=='NB': A,B=A.toarray(),B.toarray()
  model.fit(A,Y[fit]); prob=model.predict_proba(B)[:,1]; h=prob>=.5; co=getattr(model,'coef_',None)
  record=dict(setting=setting,held=held,model=m,features=k,n_train=len(fit),n_test=len(b),prevalence=Y[b].mean(),param=str(p),cv_auc=np.mean(vals[m,k][p]),auc=roc_auc_score(Y[b],prob),accuracy=accuracy_score(Y[b],h),precision=precision_score(Y[b],h,zero_division=0),recall=recall_score(Y[b],h),f1=f1_score(Y[b],h,zero_division=0),sparsity=float(np.mean(abs(co)<1e-8)) if co is not None else np.nan)
  R.append(record)
  if m=='L1':
   C[:]=[r for r in C if not (r.get('setting')==setting and r.get('held')==held and r.get('model')==m and r.get('features')==k)]
   C.extend(dict(setting=setting,held=held,model=m,features=k,feature=z,coef=v) for z,v in zip(ns,co[0]))
  prediction=pd.DataFrame(dict(setting=setting,held=held,model=m,features=k,param=str(p),id=d.id.iloc[b].to_numpy(),y=Y[b],score=prob))
  pred_path=P/('pred_'+setting.replace(' ','_')+'_'+held+'_'+mode+'_'+m+'_'+k+'.csv.gz')
  atomic_csv(prediction,pred_path)
  if m=='L1': atomic_csv(pd.DataFrame(C),P/'coefficients.csv')
  atomic_csv(pd.DataFrame(R),P/'metrics.csv')
  done.add((setting,held,m,k)); pred.append(prediction)
  print('checkpoint',setting,held,m,k,'param',p,'auc',round(record['auc'],3),flush=True)
 print(setting,held,[(r['model'],r['features'],round(r['auc'],3)) for r in R[-len(configs):]],flush=True)
import warnings
warnings.filterwarnings('ignore')
mode=os.environ.get('MODE','ling')
configs=[('L2',k) for k in ['style','lex','ling']]+[('L1','ling')] if mode=='ling' else [('RF','ling'),('MLP','ling'),('NB','ling')] if mode=='models' else [('L2',k) for k in ['word','char','tfidf','all','no_style','no_lex']]+[('L1','all')]
run('ID','all',a,b,configs)
for m in sorted(set(M)-{'human'}): run('Generator OOD',m,a[M[a]!=m],b[np.isin(M[b],['human',m])],configs)
for z in sorted(set(D)): run('Domain OOD',z,a[D[a]!=z],b[D[b]==z],configs)
