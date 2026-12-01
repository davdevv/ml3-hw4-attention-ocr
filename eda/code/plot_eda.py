from pathlib import Path
from collections import Counter
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator

root=Path('outputs/eda')
figdir=root/'figures'
figdir.mkdir(exist_ok=True)
df=pd.read_pickle('work/eda_cache/enriched.pkl')
train=df[df.subset!='test']
pairs=pd.read_pickle('work/eda_cache/near_pairs.pkl')
summary=json.loads((root/'statistics.json').read_text())
colors={'simple':'#2463A6','complex':'#CF6A32','test':'#258574'}
order=['simple','complex','test']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,'figure.titlesize':16,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True,'savefig.facecolor':'white'})
figures=[]

def save(fig,name,title,caption):
    fig.savefig(figdir/(name+'.png'),dpi=170,bbox_inches='tight',metadata={'Software':'Matplotlib'})
    fig.savefig(figdir/(name+'.svg'),bbox_inches='tight',metadata={'Creator':'Matplotlib'})
    plt.close(fig)
    figures.append({'id':name,'title':title,'caption':caption,'file':'figures/'+name+'.png'})

def ecdf(ax,col,label,log=False):
    for s in order:
        a=np.sort(df.loc[df.subset==s,col].to_numpy())
        ax.plot(a,np.arange(1,len(a)+1)/len(a),label=s,color=colors[s],lw=2)
    ax.set_xlabel(label)
    ax.set_ylabel('Доля изображений не выше значения')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    if log: ax.set_xscale('log')

fig,axs=plt.subplots(1,3,figsize=(13,4.2),layout='constrained')
cnt=df.subset.value_counts().reindex(order)
axs[0].bar(order,cnt,color=[colors[x] for x in order])
axs[0].set_ylabel('Изображения')
for i,n in enumerate(cnt): axs[0].text(i,n+300,f'{n:,}'.replace(',',' '),ha='center')
axs[0].set_ylim(0,cnt.max()*1.16)
length=pd.crosstab(train.subset,train.length).reindex(order[:2]).rename(columns={8.0:'8 символов',9.0:'9 символов'})
length.div(length.sum(axis=1),axis=0).plot.bar(stacked=True,ax=axs[1],color=['#6588AF','#273C5D'],rot=0)
axs[1].yaxis.set_major_formatter(PercentFormatter(1));axs[1].set_xlabel('');axs[1].set_ylabel('Доля изображений');axs[1].legend(fontsize=8,loc='upper right')
source=pd.DataFrame({'Kaggle: описание':[28053,7012],'Скачанные файлы':[len(train),len(df)-len(train)]},index=['train','test'])
source.plot.bar(ax=axs[2],rot=0,color=['#A6ADB8','#263C58']);axs[2].set_ylabel('Изображения');axs[2].legend(fontsize=8)
save(fig,'01_composition','Состав данных и расхождение с описанием','Числа получены из файлов. Длины подписей доступны только для обучения. Общий размер набора совпадает с описанием, распределение между train и test — нет.')

fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for ax,col,label,log in zip(axs.flat,['width','height','aspect','pixels'],['Ширина, пиксели','Высота, пиксели','Ширина / высота','Площадь, пиксели²'],[True,True,False,True]): ecdf(ax,col,label,log)
axs[0,0].legend()
save(fig,'02_geometry','Размеры и пропорции изображений','Показаны все файлы. Логарифмические оси ширины, высоты и площади позволяют видеть как маленькие изображения, так и крупные кадры; по вертикали накопленная доля.')

fig,axs=plt.subplots(1,3,figsize=(13,4.3),layout='constrained',sharex=True,sharey=True)
for ax,s in zip(axs,order):
    g=df[df.subset==s]
    ax.hexbin(g.width,g.height,xscale='log',yscale='log',gridsize=35,bins='log',mincnt=1,cmap='Blues',vmin=1,vmax=6500)
    ax.plot([30,4000],[6,800],'--',color='#DD6B38',lw=1,label='Пропорция 5:1')
    ax.set(title=s,xlabel='Ширина, пиксели',xlim=(30,4000),ylim=(9,3000))
axs[0].set_ylabel('Высота, пиксели');axs[0].legend(fontsize=8)
fig.colorbar(axs[-1].collections[0],ax=axs,label='Число файлов в ячейке',shrink=.7)
save(fig,'03_geometry_density','Типовые размеры и большие кадры','Одинаковая шкала цвета для трёх частей. Скопление 160×32 — общий режим подготовки данных; крупные почти квадратные изображения требуют отдельного внимания к предобработке.')

fig,axs=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
modes=pd.crosstab(df.subset,df['mode']).reindex(order).reindex(columns=['RGB','L','RGBA'],fill_value=0)
modes.div(modes.sum(axis=1),axis=0).plot.bar(stacked=True,ax=axs[0],rot=0,color=['#6386B1','#C4CAD2','#D88743'])
axs[0].yaxis.set_major_formatter(PercentFormatter(1));axs[0].set_xlabel('');axs[0].set_ylabel('Доля изображений');axs[0].legend(fontsize=8)
for s in order:
    a=df[df.subset==s].height
    thresholds=np.arange(10,65)
    axs[1].plot(thresholds,[np.mean(a<t) for t in thresholds],label=s,color=colors[s])
axs[1].axvline(24,ls='--',c='#666',lw=1);axs[1].yaxis.set_major_formatter(PercentFormatter(1));axs[1].set_xlabel('Порог исходной высоты, пиксели');axs[1].set_ylabel('Доля изображений ниже порога');axs[1].legend()
save(fig,'04_modes_resolution','Цветовые форматы и исходное разрешение','L означает одноканальное изображение. Порог 24 пикселя — диагностический ориентир, а не критерий удаления; маленький кадр может оставаться читаемым.')

fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained')
for ax,col,label,log in zip(axs.flat,['gray_mean','contrast_p90','laplacian_var_192x64','entropy','chroma_mean','edge_density'],['Средняя яркость, 0–255','Контраст P95−P5, 0–255','Дисперсия лапласиана','Энтропия, бит','Средний разброс RGB-каналов','Доля пикселей границ'],[False,False,True,False,False,False]): ecdf(ax,col,label,log)
axs[0,0].legend()
save(fig,'05_quality','Яркость, контраст и текстура','Яркость, контраст, энтропия, границы и лапласиан измерены после приведения к 192×64. Это относительные признаки изображения, а не прямые оценки читаемости или качества OCR. Цветность измерена на исходном RGB.')

cols=['height','aspect','gray_mean','contrast_p90','entropy','laplacian_var_192x64','edge_density','chroma_mean']
labels=['Высота','Пропорция','Яркость','Контраст','Энтропия','Лапласиан','Границы','Цветность']
fig,axs=plt.subplots(1,3,figsize=(15,5.8),layout='constrained')
for ax,s in zip(axs,order):
    a=df[df.subset==s][cols].corr(method='spearman').to_numpy()
    im=ax.imshow(a,vmin=-1,vmax=1,cmap='RdBu_r')
    ax.set_xticks(range(len(cols)),labels,rotation=60,ha='right');ax.set_yticks(range(len(cols)),labels);ax.set_title(s);ax.grid(False)
fig.colorbar(im,ax=axs,shrink=.7,label='Корреляция Спирмена')
save(fig,'06_correlations','Связи между свойствами изображений','Корреляции показывают совместное изменение признаков и не устанавливают причины. Сильная зависимость резкости от контраста объясняет, почему один порог лапласиана не подходит для автоматической очистки.')

fig,axs=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
ct=pd.read_csv(root/'tables/characters.csv')
for ax,alphabet in zip(axs,['0123456789','ABCEHKMOPTXY']):
    for j,scope in enumerate(['train_all','unique_labels']):
        sub=ct[ct.scope==scope].set_index('char')
        vals=[sub.loc[c,'share'] for c in alphabet]
        ax.bar(np.arange(len(alphabet))+(j-.5)*.38,vals,width=.38,label={'train_all':'Все изображения','unique_labels':'Уникальные номера'}[scope],color=['#2463A6','#CF6A32'][j])
    ax.set_xticks(range(len(alphabet)),list(alphabet));ax.set_xlabel('Символ');ax.set_ylabel('Доля среди всех символов');ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(fontsize=8)
save(fig,'07_alphabet','Алфавит и влияние повторяющихся номеров','Знаменатель — все символы соответствующей выборки, включая цифры и буквы. Сравнение с уникальными номерами отделяет частоты надписей от частоты повторных кадров.')

pos=pd.read_csv(root/'tables/position_characters.csv')
fig,axs=plt.subplots(1,2,figsize=(13,8),layout='constrained')
alphabet=summary['labels']['alphabet']
for ax,length in zip(axs,[8,9]):
    matrix=pos[pos.length==length].pivot(index='char',columns='position',values='share').reindex(list(alphabet)).to_numpy()
    im=ax.imshow(matrix,aspect='auto',vmin=0,vmax=1,cmap='Blues')
    ax.set_xticks(range(length),range(1,length+1));ax.set_yticks(range(len(alphabet)),list(alphabet));ax.set_xlabel('Позиция в строке');ax.set_title(f'{length} символов');ax.grid(False)
fig.colorbar(im,ax=axs,shrink=.6,label='Доля символа в позиции')
save(fig,'08_positions','Структура номера по позициям','Доли нормированы отдельно в каждой позиции и длине. Все обучающие подписи соответствуют формату: буква, три цифры, две буквы, две или три цифры региона. Это свойство разметки обучения, а не доказательство формата скрытого теста.')

regions=pd.read_csv(root/'tables/regions.csv',dtype={'region':str})
fig,axs=plt.subplots(1,2,figsize=(13,7),layout='constrained')
r=regions.head(18).iloc[::-1]
y=np.arange(len(r))
axs[0].barh(y-.18,r.image_share,height=.36,label='Изображения',color='#2463A6');axs[0].barh(y+.18,r.unique_share,height=.36,label='Уникальные номера',color='#CF6A32');axs[0].set_yticks(y,r.region);axs[0].xaxis.set_major_formatter(PercentFormatter(1));axs[0].set_xlabel('Доля внутри обучающей выборки');axs[0].set_ylabel('Код региона из подписи');axs[0].legend()
axs[1].plot(np.arange(1,len(regions)+1),regions.image_share.cumsum(),label='Изображения',color='#2463A6');axs[1].plot(np.arange(1,len(regions)+1),regions.unique_share.cumsum(),label='Уникальные номера',color='#CF6A32');axs[1].set_xlabel('Число кодов, от самых частых');axs[1].set_ylabel('Накопленная доля');axs[1].yaxis.set_major_formatter(PercentFormatter(1));axs[1].legend();axs[1].set_ylim(0,1.02)
save(fig,'09_regions','Концентрация кодов регионов','Коды прочитаны из подписей и не сопоставлялись с географическим справочником. Порядок на обеих панелях определяется числом изображений; единица сравнения указана в легенде.')

lc=train.label.value_counts()
fig,axs=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
freq=lc.value_counts().sort_index();axs[0].bar(freq.index,freq.values,color='#2463A6');axs[0].set_xscale('log');axs[0].set_yscale('log');axs[0].set_xlabel('Кадров одного номера');axs[0].set_ylabel('Уникальных номеров')
axs[1].plot(np.arange(1,len(lc)+1),lc.cumsum()/lc.sum(),color='#2463A6');axs[1].set_xscale('log');axs[1].set_xlabel('Число наиболее частых номеров');axs[1].set_ylabel('Доля обучающих изображений');axs[1].yaxis.set_major_formatter(PercentFormatter(1))
s=summary['labels'];cats=['Только simple','Обе части','Только complex'];vals=[s['simple_unique']-s['shared_between_sources'],s['shared_between_sources'],s['complex_unique']-s['shared_between_sources']];axs[2].bar(cats,vals,color=[colors['simple'],'#705D99',colors['complex']]);axs[2].tick_params(axis='x',rotation=20);axs[2].set_ylabel('Уникальных номеров')
for i,n in enumerate(vals):axs[2].text(i,n+80,f'{n:,}'.replace(',',' '),ha='center')
axs[2].set_ylim(0,max(vals)*1.16)
save(fig,'10_repeated_labels','Повторные кадры и пересечение simple / complex','Повторяющаяся подпись не означает одинаковые пиксели. Но она создаёт риск узнавания уже встречавшегося номера при случайной валидации.')

fig,axs=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
d=summary['duplicates'];labels=['Группы повторов\nв train','Группы пересечения\ntrain ↔ test','Тестовые файлы\nс точной копией в train','Конфликтующие\nгруппы подписей'];vals=[d['train_groups'],d['cross_train_test_groups'],d['test_images_matching_train'],d['conflict_groups']]
axs[0].barh(labels[::-1],vals[::-1],color=['#B64C4C','#258574','#705D99','#2463A6']);axs[0].set_xlabel('Число объектов указанного типа')
for i,v in enumerate(vals[::-1]):axs[0].text(v+1,i,str(v),va='center')
axs[0].set_xlim(0,max(vals)*1.2)
h=df.groupby('hash').size();sizes=h[h>1].value_counts().sort_index();axs[1].bar(sizes.index,sizes.values,color='#2463A6');axs[1].set_xlabel('Изображений в группе одинаковых пикселей');axs[1].set_ylabel('Групп');axs[1].xaxis.set_major_locator(MaxNLocator(integer=True))
save(fig,'11_exact_duplicates','Точные повторы и конфликты разметки','Совпадение установлено по размеру и SHA-256 декодированного RGB. На левой панели разные единицы подсчёта подписаны явно; показатели не складываются друг с другом.')

strict=pairs[pairs.strict_candidate]
fig,axs=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
counts=pairs.phash_distance.value_counts().sort_index();axs[0].bar(counts.index,counts.values,color='#708DAC');axs[0].set_xlabel('Расстояние pHash, биты');axs[0].set_ylabel('Пар-кандидатов');axs[0].set_xticks(range(5))
patterns=[]
for r in strict.itertuples():
 patterns.append('test ↔ test' if r.a_subset=='test' and r.b_subset=='test' else 'train ↔ test' if r.train_test else 'train ↔ train')
c=Counter(patterns);axs[1].bar(list(c),list(c.values()),color=['#2463A6','#258574','#8B7CA7']);axs[1].set_ylabel('Визуально близких пар');axs[1].tick_params(axis='x',rotation=15)
thresholds=[.95,.97,.98,.985,.99,.995]
axs[2].plot(thresholds,[int(((pairs.ncc>=t)&(pairs.mae<=12)&~pairs.pixel_exact).sum()) for t in thresholds],marker='o',color='#2463A6');axs[2].axvline(.985,color='#B64C4C',ls='--');axs[2].set_xlabel('Минимальная корреляция NCC');axs[2].set_ylabel('Пар после фильтра')
save(fig,'12_near_duplicates','Визуальная близость и чувствительность к порогу','Полный поиск pHash ≤4 по всему набору. Строгий фильтр: NCC ≥0,985 и средняя разница яркости ≤12 на 96×32; точные повторы исключены. Это кандидаты на повтор, а не подтверждённая идентичность сцены.')

spl=pd.read_csv(root/'tables/split_comparison.csv')
methods=['random','label','label_and_near'];methodlabels=['Случайно\nпо файлам','По номеру','По номеру\nи близким кадрам']
fig,axs=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
for ax,col,title in zip(axs,['shared_label_share','shared_pixel_share','near_pair_validation_share'],['Номер уже есть в обучении','Пиксельная копия есть в обучении','Близкая пара пересекает части']):
    g=spl.groupby('method')[col].agg(['mean','min','max']).reindex(methods)
    ax.bar(range(3),g['mean']*100,color=['#BF6044','#4C7DAD','#258574'],yerr=np.array([g['mean']-g['min'],g['max']-g['mean']])*100,capsize=4)
    ax.set_xticks(range(3),methodlabels);ax.set_ylabel('Доля валидационных изображений, %');ax.set_title(title)
    for i,v in enumerate(g['mean']*100):ax.text(i,g['max'].iloc[i]*100+max(.03,g['mean'].max()*100*.03),f'{v:.2f}%',ha='center')
    ax.set_ylim(0,max(.2,g['max'].max()*100*1.25))
save(fig,'13_split_leakage','Независимость валидации зависит от разбиения','Пять фиксированных seed, валидация около 1/7 данных; восемь файлов с точными конфликтами исключены. Столбцы — среднее, усики — минимум и максимум. Это измеренная утечка, не измеренное изменение качества модели.')

fig,axs=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
for ax,col,title in zip(axs,['validation_share','char_js_distance','region_js_distance'],['Доля валидации','Различие частот символов','Различие частот регионов']):
    vals=[spl[spl.method==m][col].values for m in methods]
    ax.boxplot(vals,tick_labels=methodlabels,patch_artist=True,boxprops={'facecolor':'#AFC8DF'});ax.set_title(title)
    if col=='validation_share':ax.yaxis.set_major_formatter(PercentFormatter(1))
    else:ax.set_ylabel('Расстояние Йенсена — Шеннона, 0–1')
save(fig,'14_split_balance','Цена независимой валидации — более заметное различие составов','Пять разбиений на метод. Группы не позволяют идеально выровнять частоты редких номеров и регионов. Расстояние 0 означает совпадение распределений; величина не является ошибкой OCR.')

shift=pd.read_csv(root/'tables/distribution_shift.csv')
features=shift[shift.reference=='train'].sort_values('ks_statistic',ascending=False).feature.tolist()
short={'width':'Ширина','height':'Высота','aspect':'Пропорция','pixels':'Площадь','file_bytes':'Размер PNG','gray_mean':'Яркость','gray_std':'Станд. отклонение яркости','contrast_p90':'Контраст','dark_share':'Тёмные пиксели','bright_share':'Светлые пиксели','entropy':'Энтропия','laplacian_var_192x64':'Лапласиан','gradient_mean':'Градиент','edge_density':'Границы','chroma_mean':'Цветность','mode_gray':'Режим L','mode_rgba':'Режим RGBA'}
fig,ax=plt.subplots(figsize=(10,7),layout='constrained')
for j,ref in enumerate(['train','simple','complex']):
    g=shift[shift.reference==ref].set_index('feature').loc[features]
    ax.barh(np.arange(len(features))+(j-1)*.25,g.ks_statistic,height=.24,label='test vs '+ref,color=['#273C5D',colors['simple'],colors['complex']][j])
ax.set_yticks(range(len(features)),[short[c] for c in features]);ax.invert_yaxis();ax.set_xlabel('Максимальный разрыв накопленных распределений (KS)');ax.legend(loc='lower right')
save(fig,'15_distribution_shift','Отличия теста от обучения по отдельным признакам','KS — размер различия распределений, а не p-value. Из-за повторных кадров тесты значимости с независимыми наблюдениями здесь могли бы быть слишком уверенными; выводы основаны на размерах различий.')

aucs=pd.read_csv(root/'tables/domain_auc.csv');roc=pd.read_csv(root/'tables/domain_roc.csv')
fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
names={'geometry':'Размеры и пропорции','appearance':'Яркость и текстура','all':'Все признаки'}
for name,col in zip(['geometry','appearance','all'],['#7092B8','#CF6A32','#258574']):
    g=roc[roc.features==name];axs[0].plot(g.fpr,g.tpr,label=f"{names[name]}: {aucs[aucs.features==name].auc.mean():.3f}",color=col)
axs[0].plot([0,1],[0,1],'--',c='#888');axs[0].set(xlabel='Доля train, ошибочно отнесённых к test',ylabel='Доля правильно распознанного test');axs[0].legend(fontsize=8)
for s in order:
    a=np.sort(df[df.subset==s].domain_score_all);axs[1].plot(a,np.arange(1,len(a)+1)/len(a),label=s,color=colors[s])
axs[1].set_xlabel('Оценка принадлежности к test');axs[1].set_ylabel('Накопленная доля');axs[1].yaxis.set_major_formatter(PercentFormatter(1));axs[1].legend()
save(fig,'16_domain_classifier','Можно ли отличить тест по свойствам изображения','Бинарный классификатор train/test: три групповых фолда, точные и строгие визуальные пары объединены. AUC 0,5 соответствует случайному ранжированию. Это диагностика различий данных; распознавание номеров здесь не обучалось.')

imp=pd.read_csv(root/'tables/domain_importance.csv').head(12).iloc[::-1]
fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
ax.barh([short[c] for c in imp.feature],imp.auc_drop_mean,xerr=imp.auc_drop_std,color='#258574',capsize=3);ax.axvline(0,color='#666',lw=1);ax.set_xlabel('Снижение AUC после перемешивания признака')
save(fig,'17_domain_importance','Важности признаков близки к нулю','AUC классификатора близка к случайной; устойчивое объяснение разделения не установлено. Важность вычислена на первом отложенном фолде, три перемешивания. Коррелирующие признаки могут замещать друг друга; это не причинное объяснение и не важность признака для OCR.')

pre=pd.read_csv(root/'tables/preprocessing_tradeoffs.csv')
fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
for j,s in enumerate(order):
    g=pre[pre.subset==s]
    labels=[f'{int(r.height)}×{int(r.width)}' for r in g.itertuples()]
    axs[0].bar(np.arange(3)+(j-1)*.24,g.share_anisotropy_gt1_5,width=.24,label=s,color=colors[s])
    axs[1].bar(np.arange(3)+(j-1)*.24,g.median_padding_share,width=.24,label=s,color=colors[s])
for ax in axs:
    ax.set_xticks(range(3),labels);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Размер входа: высота × ширина');ax.legend()
axs[0].set_ylabel('Доля кадров с растяжением осей >1,5×');axs[1].set_ylabel('Медианная доля полей при вписывании')
save(fig,'18_preprocessing','Изменение размеров: растяжение или поля','Расчёт только по геометрии кадра. Прямое растяжение меняет пропорции; вписывание сохраняет их, но оставляет поля. Ни один вариант не признан лучшим без обучения и оценки OCR; 48×192 и 64×256 имеют одинаковые пропорции.')

fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
r=train.same_adjacent_chars.astype(int).value_counts().sort_index();axs[0].bar(r.index,r.values/len(train),color='#2463A6');axs[0].set_xlabel('Число соседних одинаковых символов');axs[0].set_ylabel('Доля обучающих строк');axs[0].yaxis.set_major_formatter(PercentFormatter(1));axs[0].xaxis.set_major_locator(MaxNLocator(integer=True))
steps=(train.length+train.same_adjacent_chars).astype(int).value_counts().sort_index();axs[1].bar(steps.index,steps.values/len(train),color='#258574');axs[1].set_xlabel('Минимальная длина временной оси CTC');axs[1].set_ylabel('Доля обучающих строк');axs[1].yaxis.set_major_formatter(PercentFormatter(1));axs[1].xaxis.set_major_locator(MaxNLocator(integer=True))
save(fig,'19_ctc','Повторы символов и допустимая длина CTC','Для строки с соседними одинаковыми символами CTC требует дополнительные позиции blank: минимум равен длине строки плюс числу таких соседних пар. Это условие корректности, а не рекомендация минимизировать временную ось модели.')

fixed=pd.read_csv(root/'tables/proposed_split.csv',dtype={'region':str})
fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
for j,split in enumerate(['train','validation']):
    g=fixed[fixed.split==split]
    vals=[g.subset.eq('simple').mean(),g.length.eq(9).mean()]
    axs[0].bar(np.arange(2)+(j-.5)*.3,vals,width=.3,label=split,color=['#2463A6','#CF6A32'][j])
axs[0].set_xticks([0,1],['Доля simple','Доля строк длины 9']);axs[0].yaxis.set_major_formatter(PercentFormatter(1));axs[0].legend()
props=fixed.groupby(['region','split']).size().unstack(fill_value=0);props=props.div(props.sum(axis=0),axis=1)
axs[1].scatter(props.train,props.validation,s=25,alpha=.7,color='#258574');limit=max(props.max())*1.05;axs[1].plot([0,limit],[0,limit],'--',color='#888');axs[1].xaxis.set_major_formatter(PercentFormatter(1));axs[1].yaxis.set_major_formatter(PercentFormatter(1));axs[1].set_xlabel('Доля кода региона в train');axs[1].set_ylabel('Доля кода региона в validation')
save(fig,'20_proposed_split','Состав предложенного фиксированного разбиения','Фолд 0 при seed 42, семь фолдов с группами по номерам и строгим визуальным парам. Точки — коды регионов, линия — одинаковая доля. Полный список файлов сохранён отдельно; исходные данные не перемещались.')


source=pd.read_csv(root/'tables/source_classifier.csv')
fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
for subset in ['simple','complex']:
    vals=np.sort(source[source.subset==subset].complex_score)
    axs[0].plot(vals,np.arange(1,len(vals)+1)/len(vals),label=subset,color=colors[subset])
axs[0].set_xlabel('Оценка принадлежности к complex');axs[0].set_ylabel('Накопленная доля');axs[0].yaxis.set_major_formatter(PercentFormatter(1));axs[0].legend()
control=summary['source_control']['auc_mean']
vals=[summary['domain_auc']['all']['mean'],control]
axs[1].bar(['train / test','simple / complex'],vals,color=['#258574','#2463A6']);axs[1].axhline(.5,color='#888',ls='--');axs[1].set_ylim(0,1);axs[1].set_ylabel('Средняя AUC на трёх фолдах')
for i,v in enumerate(vals):axs[1].text(i,v+.02,f'{v:.3f}',ha='center')
save(fig,'21_source_control','Контроль: simple и complex различимы, train и test — почти нет','Одна семья классификаторов учится отличать источники по свойствам изображения. Для simple/complex группы заданы номером, для train/test — точными и строгими визуальными связями. Нулевая различимость train/test не доказывает равенство скрытых подписей или семантики.')

(root/'figures.json').write_text(json.dumps(figures,ensure_ascii=False,indent=2))
print('FIGURES DONE',len(figures))
