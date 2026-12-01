from pathlib import Path
from collections import Counter, defaultdict
import json, hashlib, platform
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance, spearmanr
from scipy.spatial.distance import jensenshannon
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.inspection import permutation_importance

cache=Path('work/eda_cache')
out=Path('outputs/eda')
out.mkdir(parents=True,exist_ok=True)
(out/'tables').mkdir(exist_ok=True)
df=pd.read_pickle(cache/'features.pkl')
pairs=pd.read_pickle(cache/'near_pairs.pkl')
train=df[df.subset!='test'].copy()
test=df[df.subset=='test'].copy()
summary={}

def native(v):
    if isinstance(v,dict): return {str(k):native(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [native(x) for x in v]
    if isinstance(v,np.generic): return v.item()
    if pd.isna(v): return None
    return v

class Union:
    def __init__(self,n): self.parent=list(range(n))
    def find(self,a):
        while self.parent[a]!=a:
            self.parent[a]=self.parent[self.parent[a]]
            a=self.parent[a]
        return a
    def merge(self,a,b):
        a,b=self.find(int(a)),self.find(int(b))
        if a!=b: self.parent[max(a,b)]=min(a,b)

feature_cols=['width','height','aspect','pixels','file_bytes','gray_mean','gray_std','contrast_p90','dark_share','bright_share','entropy','laplacian_var_192x64','gradient_mean','edge_density','chroma_mean']
summary['counts']=df.groupby('subset').size().to_dict()
summary['bytes']=df.groupby('subset').file_bytes.sum().to_dict()
summary['modes']=pd.crosstab(df.subset,df['mode']).to_dict('index')
summary['alpha_nonopaque_images']=int((df.alpha_nonopaque_share>0).sum())
summary['geometry']={s:g[feature_cols].quantile([0,.01,.05,.25,.5,.75,.95,.99,1]).to_dict() for s,g in df.groupby('subset')}
summary['small']={s:{'height_lt24':int((g.height<24).sum()),'height_lt16':int((g.height<16).sum()),'width_lt80':int((g.width<80).sum()),'standard_160x32':int(((g.width==160)&(g.height==32)).sum()),'aspect_lt2':int((g.aspect<2).sum()),'aspect_gt6':int((g.aspect>6).sum())} for s,g in df.groupby('subset')}
summary['labels']={'unique':train.label.nunique(),'lengths':train.length.value_counts().to_dict(),'alphabet':''.join(sorted(set(''.join(train.label)))),'min_ctc_steps':int((train.length+train.same_adjacent_chars).max()),'repeat_adjacent_distribution':train.same_adjacent_chars.value_counts().sort_index().to_dict()}
counts=train.label.value_counts()
summary['labels'].update({'singletons':int((counts==1).sum()),'repeated_groups':int((counts>1).sum()),'images_in_repeated_groups':int(counts[counts>1].sum()),'max_count':int(counts.max()),'top10_image_share':float(counts.head(10).sum()/len(train)),'top100_image_share':float(counts.head(100).sum()/len(train)),'top1000_image_share':float(counts.head(1000).sum()/len(train))})
ss=set(train[train.subset=='simple'].label)
cs=set(train[train.subset=='complex'].label)
summary['labels']['simple_unique']=len(ss)
summary['labels']['complex_unique']=len(cs)
summary['labels']['shared_between_sources']=len(ss&cs)
summary['labels']['images_shared_between_sources']=int(train.label.isin(ss&cs).sum())
summary['labels']['numeric_id_collisions_across_sources']=len(set(train[train.subset=='simple'].serial)&set(train[train.subset=='complex'].serial))
summary['labels']['pattern_failures']=int((~train.label.str.fullmatch(r'[ABCEHKMOPTXY]\d{3}[ABCEHKMOPTXY]{2}\d{2,3}')).sum())
charrows=[]
for scope,g in [('train_all',train),('simple',train[train.subset=='simple']),('complex',train[train.subset=='complex']),('unique_labels',train.drop_duplicates('label'))]:
    cnt=Counter(''.join(g.label))
    for c,n in sorted(cnt.items()): charrows.append({'scope':scope,'char':c,'count':n,'share':n/sum(cnt.values())})
pd.DataFrame(charrows).to_csv(out/'tables/characters.csv',index=False)
regions=train.groupby('region').agg(images=('label','size'),unique_labels=('label','nunique')).sort_values('images',ascending=False)
regions['image_share']=regions.images/len(train)
regions['unique_share']=regions.unique_labels/counts.size
regions.to_csv(out/'tables/regions.csv')
summary['regions']={'count':len(regions),'top10':regions.head(10).reset_index().to_dict('records'),'top1_share':float(regions.iloc[0].image_share),'top5_share':float(regions.head(5).image_share.sum()),'under20_images':int((regions.images<20).sum())}
label_table=train.groupby('label').agg(images=('path','size'),sources=('subset','nunique'),unique_pixels=('hash','nunique')).sort_values('images',ascending=False)
label_table.to_csv(out/'tables/label_frequencies.csv')
position_rows=[]
for length in [8,9]:
    ls=train[train.length==length].label
    for pos in range(length):
        cnt=Counter(x[pos] for x in ls)
        for c in summary['labels']['alphabet']:
            position_rows.append({'length':length,'position':pos+1,'char':c,'count':cnt[c],'share':cnt[c]/len(ls)})
pd.DataFrame(position_rows).to_csv(out/'tables/position_characters.csv',index=False)
label_hash_counts=train.groupby('hash').label.nunique()
conflict_hashes=set(label_hash_counts[label_hash_counts>1].index)
conflicts=train[train.hash.isin(conflict_hashes)]
conflicts.to_csv(out/'tables/conflicting_labels.csv',index=False)
hash_groups=df.groupby('hash').agg(images=('path','size'),sources=('subset',lambda x:','.join(sorted(set(x)))),train_images=('subset',lambda x:int((x!='test').sum())),test_images=('subset',lambda x:int((x=='test').sum())))
dups=hash_groups[hash_groups.images>1]
train_hashes=set(train.hash)
summary['duplicates']={'pixel_groups':len(dups),'pixel_extra_images':int((dups.images-1).sum()),'pixel_images_in_groups':int(dups.images.sum()),'byte_groups':int((df.file_sha256.value_counts()>1).sum()),'train_groups':int((hash_groups.train_images>1).sum()),'train_extra_images':int((hash_groups.train_images-1).clip(lower=0).sum()),'cross_train_test_groups':int(((hash_groups.train_images>0)&(hash_groups.test_images>0)).sum()),'test_images_matching_train':int(test.hash.isin(train_hashes).sum()),'conflict_groups':len(conflict_hashes),'conflict_images':len(conflicts)}
dups.to_csv(out/'tables/exact_duplicate_groups.csv')
df[df.hash.isin(dups.index)].to_csv(out/'tables/exact_duplicate_files.csv',index=False)
strict=pairs[pairs.strict_candidate]
summary['near']={'phash_le4_pairs':len(pairs),'strict_nonexact_pairs':len(strict),'strict_both_labeled':int(strict.both_labeled.sum()),'strict_same_label':int(strict.same_label.sum()),'strict_different_label':int((strict.both_labeled&~strict.same_label).sum()),'strict_train_test_pairs':int(strict.train_test.sum()),'strict_test_test_pairs':int((strict.a_subset.eq('test')&strict.b_subset.eq('test')).sum())}
near_test_ids=set(strict.loc[strict.a_subset.eq('test')&strict.b_subset.ne('test'),'a'])|set(strict.loc[strict.b_subset.eq('test')&strict.a_subset.ne('test'),'b'])
summary['near']['test_images_matching_train_candidates']=len(near_test_ids)
summary['near']['test_images_matching_train_candidates_excluding_exact']=len(near_test_ids-set(test[test.hash.isin(train_hashes)].row_id))
strict.drop(columns=['a_hash','b_hash']).to_csv(out/'tables/near_duplicate_candidates.csv',index=False)

clean=train[~train.hash.isin(conflict_hashes)].copy().reset_index(drop=True)
ids=set(clean.row_id)
ug=Union(len(df))
for _,g in clean.groupby('label'):
    for row in g.row_id.iloc[1:]: ug.merge(g.row_id.iloc[0],row)
for _,g in clean.groupby('hash'):
    for row in g.row_id.iloc[1:]: ug.merge(g.row_id.iloc[0],row)
for r in strict.itertuples():
    if r.a in ids and r.b in ids: ug.merge(r.a,r.b)
clean['group_id']=[ug.find(int(i)) for i in clean.row_id]
strata=clean.subset+'_'+clean.length.astype(int).astype(str)

def split_metrics(tridx,vaidx,method,seed):
    tr,va=clean.iloc[tridx],clean.iloc[vaidx]
    a,b=set(tr.row_id),set(va.row_id)
    near_leaked=set()
    for r in strict.itertuples():
        if r.a in a and r.b in b: near_leaked.add(r.b)
        if r.b in a and r.a in b: near_leaked.add(r.a)
    chars=sorted(set(''.join(clean.label)))
    tc,vc=Counter(''.join(tr.label)),Counter(''.join(va.label))
    regs=sorted(set(clean.region))
    rt,rv=tr.region.value_counts(),va.region.value_counts()
    return {'method':method,'seed':seed,'train_images':len(tr),'validation_images':len(va),'validation_share':len(va)/len(clean),'shared_label_rows':int(va.label.isin(set(tr.label)).sum()),'shared_label_share':float(va.label.isin(set(tr.label)).mean()),'shared_pixel_rows':int(va.hash.isin(set(tr.hash)).sum()),'shared_pixel_share':float(va.hash.isin(set(tr.hash)).mean()),'near_pair_validation_rows':len(near_leaked),'near_pair_validation_share':len(near_leaked)/len(va),'simple_share_train':float(tr.subset.eq('simple').mean()),'simple_share_validation':float(va.subset.eq('simple').mean()),'length9_share_train':float(tr.length.eq(9).mean()),'length9_share_validation':float(va.length.eq(9).mean()),'char_js_distance':float(jensenshannon([tc[c] for c in chars],[vc[c] for c in chars],base=2)),'region_js_distance':float(jensenshannon([rt.get(c,0) for c in regs],[rv.get(c,0) for c in regs],base=2))}

splitrows=[]
for seed in [17,42,73,101,2026]:
    a,b=train_test_split(np.arange(len(clean)),test_size=1/7,random_state=seed,stratify=strata)
    splitrows.append(split_metrics(a,b,'random',seed))
    for method,group in [('label',clean.label),('label_and_near',clean.group_id)]:
        splitter=StratifiedGroupKFold(n_splits=7,shuffle=True,random_state=seed)
        a,b=next(splitter.split(clean,strata,group))
        splitrows.append(split_metrics(a,b,method,seed))
        if seed==42 and method=='label_and_near':
            candidate=clean[['path','subset','label','length','region','hash','group_id']].copy()
            candidate['split']='train'
            candidate.loc[b,'split']='validation'
            candidate.to_csv(out/'tables/proposed_split.csv',index=False)
            summary['recommended_split']=splitrows[-1]
            summary['recommended_split']['groups']=int(clean.group_id.nunique())
            summary['recommended_split']['largest_group']=int(clean.groupby('group_id').size().max())
pd.DataFrame(splitrows).to_csv(out/'tables/split_comparison.csv',index=False)
summary['split_comparison']=pd.DataFrame(splitrows).groupby('method')[['shared_label_share','shared_pixel_share','near_pair_validation_share','validation_share','char_js_distance','region_js_distance']].agg(['mean','min','max']).to_dict()
print('LABELS, DUPLICATES, SPLITS DONE',flush=True)

quality_flags={}
for s,g in df.groupby('subset'):
    quality_flags[s]={'mean_below60':int((g.gray_mean<60).sum()),'contrast_below60':int((g.contrast_p90<60).sum()),'sharpness_below_train_p05':int((g.laplacian_var_192x64<train.laplacian_var_192x64.quantile(.05)).sum())}
summary['quality_flags']=quality_flags
summary['sharpness_threshold']=float(train.laplacian_var_192x64.quantile(.05))
shift=[]
for ref in ['train','simple','complex']:
    a=train if ref=='train' else df[df.subset==ref]
    for col in feature_cols:
        x,y=a[col].to_numpy(),test[col].to_numpy()
        ks=ks_2samp(x,y,method='asymp')
        scale=float(np.subtract(*np.percentile(np.r_[x,y],[75,25])))
        shift.append({'reference':ref,'feature':col,'ks_statistic':float(ks.statistic),'wasserstein_over_iqr':float(wasserstein_distance(x,y)/scale) if scale else None,'median_reference':float(np.median(x)),'median_test':float(np.median(y))})
pd.DataFrame(shift).to_csv(out/'tables/distribution_shift.csv',index=False)
summary['largest_shifts']=pd.DataFrame(shift).query("reference=='train'").sort_values('ks_statistic',ascending=False).head(6).to_dict('records')

ug=Union(len(df))
for _,g in df.groupby('hash'):
    for row in g.row_id.iloc[1:]: ug.merge(g.row_id.iloc[0],row)
for r in strict.itertuples(): ug.merge(r.a,r.b)
domain_groups=np.array([ug.find(i) for i in range(len(df))])
x=df[feature_cols].copy()
for col in ['width','height','pixels','file_bytes','laplacian_var_192x64']: x[col]=np.log1p(x[col])
x['mode_gray']=df['mode'].eq('L').astype(float)
x['mode_rgba']=df['mode'].eq('RGBA').astype(float)
y=df.subset.eq('test').astype(int).to_numpy()
feature_sets={'geometry':['width','height','aspect','pixels'],'appearance':['gray_mean','gray_std','contrast_p90','dark_share','bright_share','entropy','laplacian_var_192x64','gradient_mean','edge_density','chroma_mean'],'all':list(x.columns)}
cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
folds=list(cv.split(x,y,domain_groups))
aucrows=[]
rocs=[]
for name,cols in feature_sets.items():
    pred=np.zeros(len(df))
    for fold,(a,b) in enumerate(folds):
        model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=2,random_state=42)
        model.fit(x.iloc[a][cols],y[a])
        pred[b]=model.predict_proba(x.iloc[b][cols])[:,1]
        score=roc_auc_score(y[b],pred[b])
        aucrows.append({'features':name,'fold':fold+1,'auc':score,'validation_rows':len(b)})
        print('Domain model:',name,'fold',fold+1,'AUC',round(score,4),flush=True)
        if name=='all' and fold==0:
            imp=permutation_importance(model,x.iloc[b][cols],y[b],n_repeats=3,random_state=42,scoring='roc_auc',n_jobs=1)
            pd.DataFrame({'feature':cols,'auc_drop_mean':imp.importances_mean,'auc_drop_std':imp.importances_std}).sort_values('auc_drop_mean',ascending=False).to_csv(out/'tables/domain_importance.csv',index=False)
    fpr,tpr,_=roc_curve(y,pred)
    selected=np.unique(np.linspace(0,len(fpr)-1,min(500,len(fpr))).astype(int))
    rocs.extend({'features':name,'fpr':float(fpr[i]),'tpr':float(tpr[i])} for i in selected)
    df['domain_score_'+name]=pred
pd.DataFrame(aucrows).to_csv(out/'tables/domain_auc.csv',index=False)
pd.DataFrame(rocs).to_csv(out/'tables/domain_roc.csv',index=False)
summary['domain_auc']=pd.DataFrame(aucrows).groupby('features').auc.agg(['mean','min','max']).to_dict('index')
summary['domain_score_by_subset']=df.groupby('subset').domain_score_all.agg(['mean','median']).to_dict('index')
summary['domain_group_count']=len(set(domain_groups))

preprocess=[]
for h,w in [(32,160),(48,192),(64,256)]:
    target=w/h
    for subset,g in df.groupby('subset'):
        distortion=np.maximum(g.aspect/target,target/g.aspect)
        occupied=np.minimum(g.aspect/target,target/g.aspect)
        preprocess.append({'height':h,'width':w,'subset':subset,'median_anisotropy':float(np.median(distortion)),'p95_anisotropy':float(np.quantile(distortion,.95)),'share_anisotropy_gt1_5':float((distortion>1.5).mean()),'median_padding_share':float(np.median(1-occupied)),'p95_padding_share':float(np.quantile(1-occupied,.95)),'pixel_cost_vs32x160':h*w/(32*160)})
pd.DataFrame(preprocess).to_csv(out/'tables/preprocessing_tradeoffs.csv',index=False)
summary['preprocessing']=preprocess
summary['provenance']={'dataset':'ml-3-aim-2026-hw-4','as_of':'2026-11-27','seed':42,'images':len(df),'feature_resolution':'192x64 grayscale','near_hash':'64-bit DCT median hash, distance <=4','near_pixel_rule':'NCC >=0.985 and MAE <=12 on 96x32 grayscale; pixel-exact pairs excluded','near_search':'exhaustive radius-4 search using five disjoint hash blocks','split_seeds':[17,42,73,101,2026],'domain_model':'HistGradientBoostingClassifier; 3 group-stratified folds; groups join exact and strict visual candidates','software':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__}}
Path(cache/'enriched.pkl').write_bytes(b'')
df.to_pickle(cache/'enriched.pkl')
df.to_csv(out/'tables/image_features.csv.gz',index=False)
with (out/'statistics.json').open('w') as f: json.dump(native(summary),f,ensure_ascii=False,indent=2)
print(json.dumps(native({k:summary[k] for k in ['labels','regions','duplicates','near','recommended_split','domain_auc','domain_score_by_subset','largest_shifts']}),ensure_ascii=False,indent=2),flush=True)
print('ANALYSIS DONE',flush=True)
