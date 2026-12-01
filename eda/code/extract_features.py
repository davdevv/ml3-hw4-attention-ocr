from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, time, os
import numpy as np
import pandas as pd
import cv2
from PIL import Image

cv2.setNumThreads(1)
root = Path(os.environ['DATASET_ROOT'])
manifest = []
for subset,folder in [('simple','train/train/simple'),('complex','train/train/complex'),('test','test/result')]:
    for path in sorted((root/folder).glob('*.png')):
        manifest.append({'path':str(path.relative_to(root)),'subset':subset,'label':path.stem.rsplit('_',1)[-1] if subset!='test' else None})
cache = Path('work/eda_cache')
cache.mkdir(exist_ok=True)
thumbs = np.lib.format.open_memmap(cache/'thumbs.npy', mode='w+', dtype=np.uint8, shape=(len(manifest),32,96))

def extract(item):
    i,r = item
    path = root/r['path']
    data = path.read_bytes()
    with Image.open(path) as im:
        im.load()
        rgb = np.asarray(im.convert('RGB'))
        rgba_nonopaque = float(np.mean(np.asarray(im.getchannel('A'))<255)) if im.mode == 'RGBA' else 0.0
        native = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(native,(192,64),interpolation=cv2.INTER_AREA if native.size>192*64 else cv2.INTER_CUBIC)
        thumb = cv2.resize(native,(96,32),interpolation=cv2.INTER_AREA)
        small = cv2.resize(native,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
        low = cv2.dct(small)[:8,:8].flatten()
        bits = low > np.median(low[1:])
        phash = int.from_bytes(np.packbits(bits).tobytes(),'big')
        sobx = cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
        soby = cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
        hist = np.bincount(gray.ravel(),minlength=256).astype(float)
        prob = hist[hist>0]/gray.size
        q = np.percentile(gray,[5,50,95])
        row = dict(r)
        row.update({'width':im.width,'height':im.height,'mode':im.mode,'hash':hashlib.sha256(str((im.width,im.height)).encode()+rgb.tobytes()).hexdigest()})
        label = r['label']
        row.update({'row_id':i,'file_bytes':len(data),'file_sha256':hashlib.sha256(data).hexdigest(),'phash':f'{phash:016x}','aspect':im.width/im.height,'pixels':im.width*im.height,'gray_mean':float(gray.mean()),'gray_std':float(gray.std()),'gray_p05':q[0],'gray_p50':q[1],'gray_p95':q[2],'contrast_p90':float(q[2]-q[0]),'dark_share':float(np.mean(gray<20)),'bright_share':float(np.mean(gray>235)),'entropy':float(-np.sum(prob*np.log2(prob))),'laplacian_var_192x64':float(cv2.Laplacian(gray,cv2.CV_32F).var()),'gradient_mean':float(np.sqrt(sobx**2+soby**2).mean()),'edge_density':float(np.mean(cv2.Canny(gray,80,160)>0)),'chroma_mean':float((rgb.max(axis=2).astype(float)-rgb.min(axis=2)).mean()),'alpha_nonopaque_share':rgba_nonopaque,'length':len(label) if label else np.nan,'region':label[6:] if label else None,'serial':int(path.stem.split('_')[1]) if label else int(path.stem),'same_adjacent_chars':sum(a==b for a,b in zip(label,label[1:])) if label else np.nan})
        return row,thumb

rows=[]
start=time.time()
with ThreadPoolExecutor(max_workers=4) as pool:
    for row,thumb in pool.map(extract,enumerate(manifest)):
        rows.append(row)
        thumbs[row['row_id']]=thumb
        if len(rows)%5000==0:
            print('Images processed:',len(rows),'seconds:',round(time.time()-start,1),flush=True)
thumbs.flush()
df=pd.DataFrame(rows)
df.to_pickle(cache/'features.pkl')
df.to_csv(cache/'image_features.csv.gz',index=False)
print('FEATURES DONE',len(df),round(time.time()-start,1),flush=True)
