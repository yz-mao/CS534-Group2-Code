import os
os.environ['MODE']='tfidf'
from pathlib import Path
p=Path(__file__).parent
src=(p/'resume.py').read_text().split("import warnings\nwarnings.filterwarnings")[0]
exec(src)
from sklearn.feature_extraction.text import CountVectorizer,TfidfTransformer
import hashlib
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
import time
cache={}
from scipy.sparse import save_npz,load_npz,vstack
cache['word']=load_npz(P/'hash_word.npz')
v=HashingVectorizer(analyzer='char',ngram_range=(3,4),n_features=8192,alternate_sign=False,norm=None,dtype=np.float32)
parts=[]
for i in range(0,len(T),1000):
 f=P/f'char_chunk_{i:05d}.npz'
 try: z=load_npz(f); assert z.shape==(min(1000,len(T)-i),8192)
 except Exception:
  z=v.transform(T[i:i+1000]); tmp=f.with_suffix('.tmp.npz'); save_npz(tmp,z); os.replace(tmp,f)
 parts.append(z); print('char cache',i,flush=True)
cache['char']=vstack(parts,format='csr'); del parts
oldfeat=feat
K.update({'hash_word':['word'],'hash_char':['char'],'hash_tfidf':['word','char'],'hash_all':['style','lex','word','char'],'hash_no_style':['lex','word','char'],'hash_no_lex':['style','word','char']})
def feat(a,b,keys):
 out,names=oldfeat(a,b,set(keys)-{'word','char'})
 for k in ['word','char']:
  if k in keys:
   v=TfidfTransformer(sublinear_tf=True);out[k]=(v.fit_transform(cache[k][a]),v.transform(cache[k][b]));names[k]=[k+':hash'+str(i) for i in range(cache[k].shape[1])]
 return out,names
import warnings;warnings.filterwarnings('ignore')
K['hash_no_word']=['style','lex','char']; mode='hashed_char'; configs=[('L2',k) for k in ['hash_char','hash_tfidf','hash_all','hash_no_style','hash_no_lex','hash_no_word']]+[('L1','hash_all')]
import os
jobs=[('ID','all',a,b)]+[('Generator OOD',m,a[M[a]!=m],b[np.isin(M[b],['human',m])]) for m in sorted(set(M)-{'human'})]+[('Domain OOD',z,a[D[a]!=z],b[D[b]==z]) for z in sorted(set(D))]
stage=os.environ.get('STAGE','all').lower()
if stage not in {'all','domain','generator'}: raise ValueError("STAGE must be 'all', 'domain', or 'generator'")
if stage=='domain': jobs=[j for j in jobs if j[0]=='Domain OOD']
if stage=='generator': jobs=[j for j in jobs if j[0]=='Generator OOD']
for config in sorted(configs,key=lambda c: (c != ("L2","hash_all"), configs.index(c))):
 for setting,held,aa,bb in jobs:
  if (setting,held,*config) in done: continue
  print('start',setting,held,config,flush=True)
  mode='hashed_char_'+config[0]+'_'+config[1]; run(setting,held,aa,bb,[config]); done.add((setting,held,*config)); pred.clear()
