from pathlib import Path
from collections import defaultdict
import time
import numpy as np
import pandas as pd

cache=Path('work/eda_cache')
df=pd.read_pickle(cache/'features.pkl')
hashes=np.array([int(h,16) for h in df.phash],dtype=np.uint64)
lookup=np.array([bin(i).count('1') for i in range(256)],dtype=np.uint8)
buckets=[defaultdict(list) for _ in range(5)]
widths=[13,13,13,13,12]
shifts=np.cumsum([0]+widths[:-1])
pairs=[]
started=time.time()
for i,h in enumerate(hashes):
    v=int(h)
    keys=[(v>>int(s))&((1<<w)-1) for s,w in zip(shifts,widths)]
    candidates=set()
    for b,k in zip(buckets,keys):
        candidates.update(b[k])
    if candidates:
        js=np.fromiter(candidates,dtype=np.int32)
        x=np.bitwise_xor(h,hashes[js])
        distances=lookup[x.view(np.uint8).reshape(-1,8)].sum(axis=1)
        for j,d in zip(js[distances<=4],distances[distances<=4]):
            pairs.append((int(j),i,int(d)))
    for b,k in zip(buckets,keys):
        b[k].append(i)
    if (i+1)%5000==0:
        print('Near search:',i+1,'pairs:',len(pairs),'seconds:',round(time.time()-started,1),flush=True)
ps=pd.DataFrame(pairs,columns=['a','b','phash_distance'])
thumbs=np.load(cache/'thumbs.npy',mmap_mode='r')
correlations=[]
maes=[]
for start in range(0,len(ps),1000):
    part=ps.iloc[start:start+1000]
    a=np.asarray(thumbs[part.a],dtype=np.float32).reshape(len(part),-1)
    b=np.asarray(thumbs[part.b],dtype=np.float32).reshape(len(part),-1)
    maes.extend(np.mean(np.abs(a-b),axis=1).tolist())
    a-=a.mean(axis=1,keepdims=True)
    b-=b.mean(axis=1,keepdims=True)
    den=np.sqrt(np.sum(a*a,axis=1)*np.sum(b*b,axis=1))
    correlations.extend(np.divide(np.sum(a*b,axis=1),den,out=np.zeros_like(den),where=den>0).tolist())
ps['ncc']=correlations
ps['mae']=maes
for side in ['a','b']:
    for field in ['subset','label','hash']:
        ps[side+'_'+field]=df.loc[ps[side],field].to_numpy()
ps['pixel_exact']=ps.a_hash.eq(ps.b_hash)
ps['same_label']=ps.a_label.eq(ps.b_label)&ps.a_label.notna()
ps['both_labeled']=ps.a_label.notna()&ps.b_label.notna()
ps['train_test']=(ps.a_subset.eq('test')^ps.b_subset.eq('test'))
ps['strict_candidate']=(ps.ncc>=.985)&(ps.mae<=12)&~ps.pixel_exact
ps.to_pickle(cache/'near_pairs.pkl')
ps.to_csv(cache/'near_duplicate_pairs.csv.gz',index=False)
print('NEAR DONE',len(ps),'strict',int(ps.strict_candidate.sum()),'seconds',round(time.time()-started,1),flush=True)
