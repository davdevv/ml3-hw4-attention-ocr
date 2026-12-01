from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

cache=Path('work/eda_cache')
out=Path('outputs/eda')
df=pd.read_pickle(cache/'features.pkl')
train=df[df.subset!='test'].copy()
features=['width','height','aspect','pixels','gray_mean','contrast_p90','entropy','laplacian_var_192x64','chroma_mean']
x=train[features].copy()
for col in ['width','height','pixels','laplacian_var_192x64']:x[col]=np.log1p(x[col])
y=train.subset.eq('complex').astype(int).to_numpy()
cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
pred=np.zeros(len(train))
scores=[]
for fold,(a,b) in enumerate(cv.split(x,y,train.label)):
 model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=2,random_state=42)
 model.fit(x.iloc[a],y[a])
 pred[b]=model.predict_proba(x.iloc[b])[:,1]
 scores.append(float(roc_auc_score(y[b],pred[b])))
 print('Source control fold',fold+1,scores[-1],flush=True)
s=json.loads((out/'statistics.json').read_text())
s['source_control']={'auc_mean':float(np.mean(scores)),'auc_folds':scores,'features':features,'grouping':'label','interpretation':'Positive control: distinguish simple from complex with the same classifier family; not an OCR score.'}
(out/'statistics.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))
pd.DataFrame({'row_id':train.row_id,'subset':train.subset,'complex_score':pred}).to_csv(out/'tables/source_classifier.csv',index=False)
