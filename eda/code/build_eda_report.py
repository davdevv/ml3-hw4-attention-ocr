from pathlib import Path
from html import escape
import base64, hashlib, json, shutil, os
import pandas as pd

root=Path('outputs/eda')
s=json.loads((root/'statistics.json').read_text())
figs=json.loads((root/'figures.json').read_text())
byid={x['id']:x for x in figs}
df=pd.read_pickle('work/eda_cache/features.pkl')
pairs=pd.read_pickle('work/eda_cache/near_pairs.pkl')
split=pd.read_csv(root/'tables/split_comparison.csv')
train=df[df.subset!='test']
N=len(train)
fmt=lambda n:f'{int(n):,}'.replace(',',' ')
pct=lambda n:f'{n*100:.1f}'.replace('.',',')+'%'
num=lambda n:f'{n:.3f}'.replace('.',',')

strict=pairs[pairs.strict_candidate].copy()
strict['a_path']=df.loc[strict.a,'path'].to_numpy()
strict['b_path']=df.loc[strict.b,'path'].to_numpy()
strict.drop(columns=['a_hash','b_hash']).to_csv(root/'tables/near_duplicate_candidates.csv',index=False)
near_conflicts=strict[strict.both_labeled & ~strict.same_label]
near_conflicts.to_csv(root/'tables/suspected_label_conflicts.csv',index=False)

source=Path(os.environ['DATASET_ROOT'])
description = source / 'Описание задачи.txt'
(root / 'source_description.txt').write_text(description.read_text() if description.exists() else 'https://www.kaggle.com/competitions/ml-3-aim-2026-hw-4')
archive = source / 'ml-3-aim-2026-hw-4.zip'
if archive.exists():
    archive_sha = hashlib.sha256()
    with archive.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            archive_sha.update(block)
    s['provenance']['archive_sha256'] = archive_sha.hexdigest()
else:
    s['provenance']['archive_sha256'] = None
s['provenance']['raw_files_modified']=False
(root/'statistics.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))

sections=[]

def table(headers,rows):
    return '<div class="table-scroll"><table><thead><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def figure(fid):
    f=byid[fid]
    data=base64.b64encode((root/f['file']).read_bytes()).decode()
    return f'<figure id="{fid}"><figcaption><strong>{escape(f["title"])}</strong></figcaption><a href="{escape(f["file"])}" target="_blank"><img src="data:image/png;base64,{data}" alt="{escape(f["title"])}" loading="lazy"></a><p class="caption">{escape(f["caption"])}</p><div class="figure-links"><a href="{f["file"]}" download>PNG</a><a href="{f["file"].replace(".png",".svg")}" download>SVG</a></div></figure>'

def section(key,title,body,figids=None):
    sections.append({'id':key,'title':title,'body':body+''.join(figure(x) for x in (figids or []))})

random=split[split.method=='random']
summary=f'''<p class="lead">Главный риск этого набора — зависимость между кадрами одного номера. Случайная валидация оставляет знакомые номера в обеих частях. Для первой модели нужен групповой split и отдельная проверка противоречивых подписей.</p>
<div class="takeaways"><p><b>{pct(random.shared_label_share.mean())} валидационных кадров</b> при случайном разбиении имеют номер, присутствующий в обучении. Разброс по пяти seed: {pct(random.shared_label_share.min())}–{pct(random.shared_label_share.max())}. Это измеренное пересечение, а не оценка величины завышения метрики OCR.</p>
<p><b>Тест похож на объединённый train по измеренным свойствам.</b> Средняя AUC различения train/test — {num(s['domain_auc']['all']['mean'])}. Контроль simple/complex даёт AUC {num(s['source_control']['auc_mean'])}: признаки позволяют различать части, когда различие существует. Равенство распределений скрытых подписей этим не доказано.</p>
<p><b>Четыре группы точных конфликтов и четыре подозрительные визуальные пары.</b> Восемь файлов с точными конфликтами исключены только из чернового разбиения; исходные данные сохранены. Близкие изображения с разными подписями требуют ручного решения.</p>
<p><b>Предобработка существенна.</b> На тесте прямое приведение к 32×160 меняет относительный масштаб осей более чем в 1,5 раза у 29,4% кадров. Увеличение разрешения и изменение пропорций следует проверять отдельными экспериментами.</p></div>'''

plan='''<ol class="plan"><li>Проверить состав, файлы и контракт submission.</li>
<li>Исследовать размеры, пропорции, цвет и относительные признаки качества.</li>
<li>Разобрать структуру разметки, частоты символов, регионов и повторных номеров.</li>
<li>Найти точные и визуальные повторы, пересечения и конфликты.</li>
<li>Сравнить три схемы валидации на пяти seed.</li>
<li>Оценить сдвиг train/test и провести контроль различимости simple/complex.</li>
<li>Сформулировать предобработку, очистку и критерии первого обучения.</li></ol><p>Все этапы выполнены. Исследование охватывает все 35 065 файлов для автоматически вычисляемых признаков. Визуальный просмотр использован для отдельных случайных кадров, крайних значений и конфликтов; он не заменяет сплошную ручную проверку разметки.</p>'''
section('plan','План и охват',plan)

rows=[]
for subset in ['simple','complex','test']:
    g=df[df.subset==subset]
    rows.append([subset,fmt(len(g)),f'{g.file_bytes.sum()/1e6:.1f} МБ',f'{int(g.width.median())} × {int(g.height.median())}',f'{g.aspect.median():.2f}',str(int((g.height<24).sum()))])
body='''<p>Единица наблюдения — одно PNG-изображение. Подпись обучения берётся из последнего сегмента имени файла; у теста подписи неизвестны. <code>submission.csv</code> содержит шаблон результата, его значения label не используются как истинные ответы.</p>'''+table(['Часть','Изображений','Объём PNG','Медианы W × H','Медиана W/H','Высота <24 px'],rows)+'''<p>Все изображения декодируются; 10 518 уникальных индексов submission совпадают с тестовыми именами. Привязку результата нужно выполнять по индексу, а не по порядку файлов: обычная сортировка имён является лексикографической. Числовой фрагмент обучающего имени не уникален между simple и complex: найдено 7 263 пересечения. Ключом записи служит полный относительный путь.</p>
<p>В описании Kaggle указаны 28 053 обучающих и 7 012 тестовых изображений; фактически скачаны 24 547 и 10 518. Это расхождение источника и файлов зафиксировано, причина изменения разделения не установлена. Для кода используется фактический контракт набора.</p><p class="source">Источник: локальные PNG, имена файлов, submission.csv и сохранённое описание соревнования. Полная таблица: <a href="tables/image_features.csv.gz">image_features.csv.gz</a>.</p>'''
section('inventory','Состав и целостность набора',body,['01_composition'])

body='''<p>У всех трёх частей медианная ширина равна 160 пикселям, но это скрывает большой разброс. Самые маленькие обучающие изображения имеют высоту 11 пикселей; максимальный кадр достигает 3264×2448. Медиана отношения ширины к высоте: 5,00 у simple, 3,62 у complex и 4,20 у test.</p>
<p>Размер 160×32 имеют 6 231 изображения simple, 4 613 complex и 4 709 test. У complex встречается больше крупных и относительно высоких кадров; визуальная проверка крайних размеров обнаружила значительный фон автомобиля вокруг номера. Размер кадра не равен размеру символов.</p>
<p><b>Практическое следствие.</b> Начинать можно с распознавания целого кадра, но качество на крупных высоких кадрах нужно измерять отдельно. Если они дают ошибки, сравнить выравнивание или выделение области номера. Само наличие большого изображения ещё не доказывает необходимость отдельного детектора.</p>'''
section('geometry','Геометрия изображений',body,['02_geometry','03_geometry_density','04_modes_resolution'])

qualityrows=[]
for subset in ['simple','complex','test']:
    g=df[df.subset==subset];q=s['quality_flags'][subset]
    qualityrows.append([subset,f'{g.gray_mean.median():.1f}',f'{g.contrast_p90.median():.1f}',f'{g.laplacian_var_192x64.median():.1f}',f'{q["mean_below60"]} ({pct(q["mean_below60"]/len(g))})',f'{q["contrast_below60"]} ({pct(q["contrast_below60"]/len(g))})'])
body='''<p>В complex есть 1 236 файлов режима L, в test — 546. В simple все файлы цветные: RGB или RGBA. У всех 63 RGBA-изображений альфа-канал полностью непрозрачен; приведение к RGB не требует выбора фона для прозрачности.</p>'''+table(['Часть','Медиана яркости','Медиана контраста','Медиана лапласиана','Средняя яркость <60','Контраст P95−P5 <60'],qualityrows)+'''<p>Границы 60 используются только для описания хвостов распределения. На обучении 1 252 кадра имеют высоту меньше 24 пикселей, на тесте — 547. Такие кадры нельзя автоматически исключать: аналогичные условия присутствуют в целевой выборке.</p>
<p>Дисперсия лапласиана связана с контрастом: корреляция Спирмена 0,75 у simple, 0,62 у complex и 0,68 у test. Фон, масштабирование и шум также влияют на значение. Поэтому более высокий показатель complex не означает, что эта часть проще для распознавания. Эти метрики годятся для отбора кадров на аудит и разбиения ошибок модели по условиям.</p>
<p><b>Рекомендация.</b> Привести каналы к RGB, сохранить разнообразие освещения и разрешений, затем сравнить RGB и grayscale на фиксированной валидации. Автоматическую очистку по одному показателю резкости пока не выполнять.</p>'''
section('quality','Цвет, яркость и относительные признаки качества',body,['05_quality','06_correlations'])

body=f'''<p>В разметке {fmt(int(train.length.sum()))} символов. Все строки имеют длину 8 или 9: {fmt(13103)} ({pct(13103/N)}) и {fmt(11444)} ({pct(11444/N)}) соответственно. Алфавит состоит из 22 символов: <code>{escape(s['labels']['alphabet'])}</code>. Кириллицы, пробелов и нарушений проверенного шаблона не обнаружено.</p>
<p>Шаблон разметки: одна буква, три цифры, две буквы, затем две или три цифры региона. Это подтверждено для всех обучающих подписей. Синтаксическая корректность не гарантирует, что подпись соответствует изображению: обнаруженные конфликты тоже проходят этот шаблон.</p>
<p>Частоты символов неравномерны, особенно у цифр регионов. График сравнивает подсчёт по всем кадрам и по уникальным номерам. Во втором случае повторные кадры одного номера не усиливают его вклад. Для начала достаточно обычного обучения; необходимость перевзвешивания следует оценить по ошибкам и частотам конкретных символов.</p>
<p>Не следует жёстко исправлять предсказания по самому частому региону. Структурное ограничение можно проверить как отдельный вариант декодирования после появления устойчивого распознавателя.</p>'''
section('labels','Алфавит и структура подписей',body,['07_alphabet','08_positions'])

body=f'''<p>В подписях найдено {s['regions']['count']} различных кодов региона. Самый частый код занимает {pct(s['regions']['top1_share'])} изображений, пять наиболее частых — {pct(s['regions']['top5_share'])}. У {s['regions']['under20_images']} кодов меньше 20 кадров. Подсчёт основан на тексте разметки; соответствие кодов действующему географическому справочнику не проверялось.</p>
<p>Всего {fmt(s['labels']['unique'])} разных номеров, из них {fmt(s['labels']['singletons'])} встречаются один раз. {pct(s['labels']['images_in_repeated_groups']/N)} кадров относятся к повторяющимся номерам. Максимум — 122 изображения одного номера; тысяча самых частых номеров даёт {pct(s['labels']['top1000_image_share'])} обучающих кадров.</p>
<p>{fmt(s['labels']['shared_between_sources'])} номеров встречаются одновременно в simple и complex. Это {fmt(s['labels']['images_shared_between_sources'])} изображений. Поэтому разделение по папкам не создаёт независимую проверку новых номеров.</p>
<p><b>Практическое следствие.</b> Основную метрику считать по изображениям, как в соревновании. Дополнительно полезен средний результат по уникальным номерам, чтобы видеть влияние повторных кадров. Качество по редким регионам следует показывать вместе с числом наблюдений; нестабильные малые группы не использовать для уверенных выводов.</p>'''
section('frequency','Повторяемость номеров и концентрация регионов',body,['09_regions','10_repeated_labels'])

body=f'''<p>По декодированным RGB-пикселям найдено {s['duplicates']['pixel_groups']} групп повторов: {s['duplicates']['pixel_images_in_groups']} файлов, {s['duplicates']['pixel_extra_images']} избыточных копий относительно одной на группу. Сравнение байтов PNG даёт только {s['duplicates']['byte_groups']} группы: одинаковые изображения могут иметь разное файловое представление.</p>
<p>В обучении есть 100 групп точных повторов и 157 избыточных файлов. Четыре группы содержат одинаковую картинку с двумя разными подписями — восемь файлов. Они вынесены в отдельную таблицу и исключены из чернового разбиения. После этого остаются 153 избыточных точных копии с согласованными подписями; их можно объединить до обучения, сохранив исходный список.</p>
<p>104 тестовых изображения имеют точную копию в обучении: {pct(104/len(df[df.subset=='test']))} теста. Дополнительно строгий визуальный фильтр связал с обучением 380 тестовых файлов; 373 из них не входят в набор точных совпадений. Всего 477 уникальных тестовых файлов имеют точную или такую визуальную связь. Последняя категория остаётся кандидатом, а не установленным совпадением содержания.</p>
<p>Полный поиск расстояния pHash ≤4 дал 4 884 пары. После проверки корреляции и средней разницы яркости осталось 991 неточная визуальная пара: 484 внутри train, 420 между train и test и 87 внутри test. Среди 484 обучающих пар у 480 подписи совпадают, у четырёх — различаются. Эти четыре пары визуально проверены и сохранены как подозрительная разметка; предложенные исправления автоматически не применялись.</p>
<p>Отсутствие связи по этому алгоритму не доказывает независимость. Он может пропускать сильные изменения ракурса, сдвиги и обрезку. Частота согласованных подписей в найденных парах не оценивает полноту поиска и не служит гарантией для тестовых пар.</p><p class="source">Аудит: <a href="tables/conflicting_labels.csv">точные конфликты</a>, <a href="tables/suspected_label_conflicts.csv">подозрительные пары</a>, <a href="tables/near_duplicate_candidates.csv">все строгие визуальные кандидаты</a>.</p>'''
section('duplicates','Дубликаты, конфликты и пересечения с тестом',body,['11_exact_duplicates','12_near_duplicates'])

r=s['recommended_split']
body=f'''<p>Сравнены три стратегии на пяти фиксированных seed: случайное разбиение файлов с сохранением долей источника и длины, группировка по номеру и группировка по номеру с дополнительным объединением строгих визуальных связей. Для каждой стратегии целевая доля валидации — 1/7; восемь файлов с точными конфликтами исключены одинаково.</p>
<p>При случайном разбиении средняя доля валидационных кадров со знакомым номером равна {pct(random.shared_label_share.mean())}; точная пиксельная копия встречается у {pct(random.shared_pixel_share.mean())}, строгая визуальная пара пересекает части у {pct(random.near_pair_validation_share.mean())}. Эти категории пересекаются, их нельзя складывать.</p>
<p>Группировка по номеру устраняет пересечение подписей и точных пикселей после исключения конфликтов. Однако некоторые визуальные пары с ошибочными подписями ещё могут оказаться по разные стороны. Дополнительное объединение таких связей устранило пересечение всех обнаруженных строгих пар на пяти проверенных разбиениях.</p>
<p>Обратная сторона — более заметные колебания состава, особенно кодов регионов. Сохранён черновик: {fmt(r['train_images'])} train, {fmt(r['validation_images'])} validation, {r['groups']} групп. В нём доля simple — {pct(r['simple_share_train'])} и {pct(r['simple_share_validation'])}, доля девятисимвольных строк — {pct(r['length9_share_train'])} и {pct(r['length9_share_validation'])}. Разница по длине составляет 3,8 процентного пункта; её следует уменьшить при окончательном выборе разбиения, используя только состав данных, без подбора по качеству модели.</p>
<p><b>Предпочтительная проверка:</b> групповая валидация на новых номерах, отдельные показатели simple/complex и длины 8/9. Если задача отдельно требует оценивать новые кадры уже знакомых номеров, это другой сценарий и его нужно считать отдельно. Случайный split не использовать как единственный показатель обобщения.</p><p class="source">Сохранены <a href="tables/split_comparison.csv">все 15 запусков</a> и <a href="tables/proposed_split.csv">черновое разбиение по файлам</a>. Оно не меняет расположение исходных данных.</p>'''
section('validation','Измеренная утечка и выбор валидации',body,['13_split_leakage','14_split_balance','20_proposed_split'])

body=f'''<p>Объединённый train и test близки по исследованным одномерным распределениям. Наибольший KS-разрыв среди 15 признаков равен {num(s['largest_shifts'][0]['ks_statistic'])}, то есть около 1,1 процентного пункта накопленной доли. Тест заметнее отличается от каждой папки по отдельности. Это согласуется с тем, что для обучения полезно использовать обе части.</p>
<p>Диагностический классификатор различает train/test с AUC {num(s['domain_auc']['all']['mean'])} на трёх отложенных групповых фолдах, диапазон {num(s['domain_auc']['all']['min'])}–{num(s['domain_auc']['all']['max'])}. Геометрия отдельно даёт {num(s['domain_auc']['geometry']['mean'])}, признаки яркости и текстуры — {num(s['domain_auc']['appearance']['mean'])}. Все результаты близки к случайному ранжированию.</p>
<p>В контрольной задаче simple/complex тот же тип модели даёт AUC {num(s['source_control']['auc_mean'])} с группировкой по номерам. Значит, отсутствие сигнала train/test не объясняется полной неспособностью этого семейства моделей использовать вычисленные признаки. Однако контроль использует другой целевой признак и не гарантирует обнаружение любого возможного сдвига.</p>
<p><b>Вывод ограничен измерениями.</b> Нет оснований заранее переобучать модель только на complex ради соответствия тесту. При этом скрытые подписи теста, реальные условия съёмки и ошибки будущего OCR здесь не сравнивались. AUC около 0,5 не является доказательством полного равенства распределений.</p>
<p>Важности признаков для train/test малы и нестабильны. Их график приведён как отрицательный диагностический результат; из него не делается вывод о значимости признаков для распознавания.</p>'''
section('shift','Сравнение обучения и теста',body,['15_distribution_shift','16_domain_classifier','21_source_control','17_domain_importance'])

body='''<p>Прямое изменение размера до 32×160 меняет относительный масштаб осей более чем в 1,5 раза у 43,7% complex, 9,8% simple и 29,4% test. Для пропорции 4:1 соответствующие доли уменьшаются до 12,3%, 1,1% и 8,1%. Это геометрический расчёт, который не определяет лучший результат распознавания.</p>
<p>Вписывание с сохранением пропорций устраняет такое растяжение, но добавляет поля. Для 48×192 медианная доля полей составляет 20% в каждой части. При наличии большого фона вокруг номера сам текст всё равно может занимать малую долю изображения.</p>
<p>Чтобы отделить изменение разрешения от изменения пропорций, сравнить размеры 32×160 и 48×240 при отношении 5:1, а также 32×128 и 48×192 при отношении 4:1. Затем отдельно сравнить прямое изменение размера и вписывание. Не менять одновременно архитектуру, аугментации и эти настройки.</p>
<p>В 48,3% обучающих строк есть соседние повторяющиеся символы. Для CTC минимальная длина временной оси равна длине строки плюс число соседних одинаковых пар; максимум в наборе — 14. При проектировании CNN необходимо вычислять фактическую длину её выхода и оставлять запас. Число классов CTC: 22 символа плюс blank.</p>
<p>Метрика соревнования — среднее ненормированное расстояние Левенштейна. Нормирование на длину строки меняет смысл оценки. Долю полностью правильных строк и ошибки по отдельным символам следует считать дополнительно, сохраняя исходную метрику основной.</p>'''
section('preprocessing','Что исследование означает для модели',body,['18_preprocessing','19_ctc'])

body='''<ol class="actions"><li><b>Утвердить очистку разметки.</b> Разобрать четыре точных конфликта и четыре визуальные пары, сохранить решение в отдельном журнале. До решения из обучения исключить точные конфликты. Подозрительные пары не исправлять по формату или частоте региона.</li>
<li><b>Закончить групповое разбиение.</b> Сохранить связность одинаковых номеров и обнаруженных повторов, уменьшить расхождение долей длины и источника в черновике. Заморозить список файлов до сравнения моделей.</li>
<li><b>Подготовить загрузчик.</b> Ключ — полный относительный путь, подпись из имени, RGB для всех файлов. Тестовый результат собирать по индексу submission. Не считать строки шаблона эталонной разметкой.</li>
<li><b>Собрать одну базовую модель.</b> CNN → последовательность → BiLSTM → CTC, проверить длины и декодирование, затем обучить на обеих частях. Вначале проверить переобучение небольшой подвыборки как диагностику реализации.</li>
<li><b>Измерять ошибки по условиям.</b> Средний Левенштейн и точное совпадение; дополнительно источник, длина, исходная высота, контраст и частотность номера. Для каждого среза сохранять размер выборки.</li>
<li><b>Проверять улучшения по одному.</b> Геометрия входа, разрешение, сохранение пропорций, умеренные фотометрические и геометрические аугментации. STN или выделение номера проверять при соответствующих ошибках модели.</li></ol><p>Не установлены оптимальная архитектура, ожидаемый балл Kaggle и выигрыш от удаления кадров. Эти вопросы требуют обучения и сравнения на зафиксированной валидации. Подготовленный материал даёт проверенную основу для такого сравнения.</p>'''
section('actions','Последовательность следующих действий',body)

body='''<p><b>Изображения.</b> Для каждой записи вычислены размеры, режим, размер файла, SHA-256 исходных байтов и декодированного RGB. Относительные яркость, контраст P95−P5, энтропия, лапласиан, градиент и границы вычислены на grayscale 192×64. Интерполяция — area при уменьшении общего числа пикселей и cubic иначе. Цветность — средний размах RGB-каналов на исходном изображении.</p>
<p><b>Визуальные связи.</b> 64-битный DCT-хеш: grayscale 32×32, блок 8×8 коэффициентов, порог по медиане без DC. Полный поиск расстояния до четырёх бит использует пять непересекающихся блоков хеша. Дополнительный фильтр на grayscale 96×32: NCC ≥0,985 и MAE ≤12. Точные пиксельные совпадения исключены из категории визуальных кандидатов. Это консервативный поиск, не полный поиск всех ракурсов одного номера.</p>
<p><b>Разбиения.</b> Seed: 17, 42, 73, 101, 2026. Случайный split стратифицирован по сочетанию источника и длины. Групповые варианты используют StratifiedGroupKFold, семь фолдов, для сравнения взят фолд 0. Вариант с визуальными связями объединяет номера и найденные строгие пары внутри обучения. Разброс по seed не является доверительным интервалом.</p>
<p><b>Различимость выборок.</b> HistGradientBoostingClassifier: 100 итераций, до 15 листьев, минимум 50 наблюдений в листе, L2=2, seed 42. Три StratifiedGroupKFold-фолда. Для train/test группы объединяют точные и строгие визуальные связи по всему набору. Для положительного контроля simple/complex группы заданы номером. В отчёте нет обучения модели распознавания текста.</p>
<p><b>Ограничения.</b> Отсутствуют источники съёмки, идентификаторы видео/автомобиля, время и координаты рамки номера. Поэтому группировка не может гарантировать независимость по камере или сцене. Метки теста неизвестны; его частоты символов и качество OCR не оценивались. Читаемость всей разметки вручную не проверена. Корреляции и диагностические классификаторы не устанавливают причин различий.</p>'''
body+=table(['Источник','Роль'],[['PNG и имена файлов','Основной источник всех измерений; 35 065 записей'],['submission.csv','Проверка идентификаторов и формата; не источник истинных ответов'],['Сохранённое описание','Правила, метрика, исходные заявленные размеры'],['Документация scikit-learn','Определения групповой валидации и ROC AUC'],['Документация SciPy','Расстояние Йенсена — Шеннона'],['Документация PyTorch','Условия и назначение CTC']])
body+='''<ul class="sources"><li><a href="https://www.kaggle.com/competitions/ml-3-aim-2026-hw-4">Соревнование Kaggle</a> · <a href="source_description.txt">сохранённое описание</a></li>
<li><a href="https://scikit-learn.org/stable/modules/cross_validation.html">Групповая и стратифицированная валидация</a></li>
<li><a href="https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html">ROC AUC</a></li>
<li><a href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html">Расстояние Йенсена — Шеннона</a></li>
<li><a href="https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html">CTC Loss</a></li></ul>'''
body+=f'<p>SHA-256 скачанного ZIP: <code class="hash">{archive_sha.hexdigest()}</code>.</p>'
body+='''<p class="source">Расчёты: <a href="statistics.json">statistics.json</a>. Код, зафиксированные версии библиотек, схема таблиц и команды воспроизведения включены в комплект исследования. Скачанные изображения и архив в этот комплект не дублируются.</p>'''
section('methods','Методика, источники и границы выводов',body)

nav=''.join(f'<a href="#{x["id"]}">{i+1:02d} · {escape(x["title"])}</a>' for i,x in enumerate(sections))
content=''.join(f'<section id="{x["id"]}"><div class="section-number">{i+1:02d}</div><h2>{escape(x["title"])}</h2>{x["body"]}</section>' for i,x in enumerate(sections))
css='''*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:24px}body{margin:0;background:#f3f5f7;color:#233247;font-family:Arial,Helvetica,sans-serif;line-height:1.65}a{color:#245e9a;text-underline-offset:3px}aside{position:fixed;inset:0 auto 0 0;width:250px;padding:36px 24px;background:#182c43;color:#e1e8f0;overflow:auto}aside .brand{font-size:12px;letter-spacing:.16em;color:#90b6d5}aside strong{display:block;font-size:22px;line-height:1.25;margin:16px 0 28px}nav a{display:block;color:#cbd9e7;text-decoration:none;font-size:12px;line-height:1.4;margin:0 0 15px}nav a:hover{color:white;text-decoration:underline}main{margin-left:250px;max-width:1410px;padding:55px 64px 100px}header{padding-bottom:30px;border-bottom:1px solid #d8e0e8}.eyebrow{text-transform:uppercase;letter-spacing:.16em;font-size:11px;color:#60738a}h1{font-size:43px;line-height:1.13;letter-spacing:-.025em;max-width:950px;margin:18px 0 22px}.meta{color:#677b92;font-size:13px}.lead{font-size:21px;line-height:1.55;max-width:960px}.takeaways{display:grid;grid-template-columns:1fr 1fr;gap:10px 32px;margin:25px 0}.takeaways p{padding-top:18px;border-top:3px solid #8cabc5;font-size:15px}.takeaways b{color:#193b58}section{position:relative;margin-top:65px;padding-top:15px;border-top:1px solid #cbd7e2}h2{font-size:27px;line-height:1.25;margin:8px 0 25px}.section-number{color:#7a96ac;font-size:12px;letter-spacing:.15em}p,li{font-size:15px}p{margin:17px 0}.plan li,.actions li{margin:12px 0}figure{margin:30px 0 42px;padding:22px;background:white;border:1px solid #e0e6ec;border-radius:8px}figcaption{margin-bottom:16px;font-size:18px;line-height:1.35}figure img{display:block;width:100%;height:auto}figure>a{display:block}.caption{font-size:12px;color:#64758a;line-height:1.55;margin-top:14px}.figure-links{display:flex;gap:16px;font-size:11px}.table-scroll{overflow:auto;margin:24px 0}table{width:100%;border-collapse:collapse;font-size:13px;background:white}th{text-align:left;color:#526c83;background:#eaf0f5}td,th{padding:12px 13px;border-bottom:1px solid #dbe3eb;vertical-align:top}code{font-family:ui-monospace,monospace;font-size:.9em;background:#e6ecf2;padding:2px 4px;border-radius:3px}.hash{word-break:break-all}.source{font-size:12px;color:#64758a}.sources{font-size:13px}.download{display:inline-block;background:#245e9a;color:white;padding:10px 17px;border-radius:5px;text-decoration:none;font-size:13px}.foot{padding-top:30px;font-size:12px;color:#6b7b8c}@media(max-width:1000px){aside{position:static;width:auto;padding:22px}aside strong{margin:5px 0 15px}nav{display:flex;flex-wrap:wrap;gap:8px 18px}nav a{margin:0;max-width:210px}main{margin:0;padding:30px 22px}h1{font-size:32px}.takeaways{grid-template-columns:1fr}.lead{font-size:18px}figure{padding:12px}}@media print{aside,.figure-links,.download{display:none}main{margin:0;padding:0;max-width:none}body{background:white}section{break-before:auto}figure{break-inside:avoid}h2{break-after:avoid}a{color:inherit}header{border:0}.takeaways{display:block}}'''
html=f'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="Исследование данных распознавания автомобильных номеров: разметка, качество, дубликаты, валидация и предобработка."><title>Исследование данных · ML3 AIM HW4</title><style>{css}</style></head><body><aside><div class="brand">ML3 AIM · HW4</div><strong>Исследование<br>данных</strong><nav>{nav}</nav></aside><main><header><div class="eyebrow">Полное исследование набора · 27 ноября 2026</div><h1>Повторные номера определяют требования к валидации</h1><div class="meta">35 065 изображений · 24 547 обучающих · 10 518 тестовых · 21 графическая панель</div>{summary}<a class="download" href="../plate_data_research.zip" download>Скачать отчёт, графики и расчёты</a></header>{content}<p class="foot">Исследование локальной копии ml-3-aim-2026-hw-4. Числа относятся к проверенному архиву. Исходные данные сохранены без изменений.</p></main></body></html>'''
(root/'report.html').write_text(html,encoding='utf-8')
print('REPORT WRITTEN',len(html.encode()),'bytes')
