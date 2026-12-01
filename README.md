# Распознавание автомобильных номеров

Решение ML3 AIM 2026 HW4: ConvNeXt Tiny с Transformer Decoder, ансамбль моделей 64 на 256 и 80 на 320, TTA, syntax-constrained beam search и MBR-декодирование. Для сдачи выбрана v6. Публичная оценка Kaggle: **0,029** по среднему расстоянию Левенштейна.

[Отчёт, 2 страницы](report/report_v6.pdf) · [Редактируемый отчёт](report/report_v6.docx) · [Соревнование](https://www.kaggle.com/competitions/ml-3-aim-2026-hw-4) · [Материалы курса](https://github.com/SergeyMalashenko/2026_ML3)

## Состав

- `eda/code/`: исследование данных, точные и близкие дубликаты, распределения, графики.
- `model.py`, `dataset.py`, `train.py`, `finetune.py`: архитектура, аугментации и обучение.
- `predict_refined.py`, `decoding_search.py`: ансамбль, TTA, beam search и MBR.
- `pixel_reference.py`, `exact_references.py`: уточнение по размеченным кадрам.
- `configs/`: параметры запусков; v6 использует `strong.json`, `refine.json`, `full80.json`.
- `results/`: сохранённые журналы обучения, параметры и выбранная конфигурация v6.
- `report/`: отчёт и графики.

`rectification.py`, CTC-модули и конфигурации STN относятся к дополнительным экспериментам. В инференсе v6 STN и CTC не используются.

В репозиторий включён код. Исходные изображения, CSV с разметкой и checkpoints нужно получить или создать отдельно. Опубликованные результаты относятся к уже выполненным запускам; точное совпадение нового обучения между платформами не гарантируется.

## Данные и окружение

Скачайте данные со страницы соревнования после принятия его правил. Папка набора должна содержать `train/train/simple/`, `train/train/complex/`, `test/result/` и исходный `submission.csv`.

Команды выполняются из корня репозитория. `DATASET_ROOT` должен указывать на распакованный набор. Обучение выполнено на Python 3.12 с MPS; поддерживаются также CUDA и CPU. Версии библиотек записаны в `requirements.txt`.

```bash
export DATASET_ROOT="$HOME/Desktop/ml-3-aim-2026-hw-4"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Для исходного EDA использовалось отдельное окружение Python 3.9.6 с зависимостями из `eda/code/requirements.txt`.

```bash
python3.9 -m venv .venv-eda
.venv-eda/bin/python -m pip install -r eda/code/requirements.txt
.venv-eda/bin/python eda/code/reproduce.py "$DATASET_ROOT" --workspace reproduced-study
python prepare_data.py --study reproduced-study/outputs/eda
```

Архив набора и локальный файл описания необязательны для повторного EDA. При их отсутствии отчёт сохраняет ссылку на Kaggle, а хеш архива остаётся пустым.

В 24 547 размеченных кадрах найдено 11 250 разных номеров. По SHA-256 размеров и RGB-пикселей выявлены четыре группы точных копий с разной разметкой; все восемь кадров исключены. Итоговый grouped split содержит 21 033 кадра для обучения и 3 506 для валидации. `prepare_data.py` пересоздаёт таблицы из EDA, а `prepare_split.py` проверяет отсутствие пересечений по номерам, хешам и найденным близким парам. Черновой split EDA отличается от итогового; напрямую для обучения он не используется.

## Обучение и выбор весов

```bash
python train.py --root "$DATASET_ROOT" --config configs/strong.json --output runs/strong --all-epochs
python finetune.py --root "$DATASET_ROOT" --init-from runs/strong/best.pt --config configs/refine.json --output runs/refine
python predict_refined.py --root "$DATASET_ROOT" --checkpoint runs/strong/best.pt --ensemble-checkpoint runs/refine/best.pt --validation --output runs/refine/ensemble_validation.csv
python evaluate_stretch.py --root "$DATASET_ROOT"
python finetune.py --root "$DATASET_ROOT" --init-from runs/refine/best.pt --config configs/full80.json --output runs/full80 --full-data
```

Первый запуск проходит все 20 эпох; второй дообучает модель 6 эпох с увеличенным входом. Скрипты сохраняют лучшие и последние веса. В выполненном эксперименте лучшими были 20-я и 2-я эпохи соответственно. Из лучших весов дообучения запускаются две фиксированные эпохи на всех 24 539 пригодных изображениях; результат сохраняется в `runs/full80/final.pt`.

`ensemble_validation.csv` нужен для вспомогательного аудита пиксельных совпадений. Это отдельная проверка постобработки; она использует метки других validation-кадров как справочник и не является независимой оценкой качества.

## Получение submission v6

```bash
python predict_refined.py --root "$DATASET_ROOT" --checkpoint runs/strong/best.pt --ensemble-checkpoint runs/full80/final.pt --stretch-weight 0.25 --output runs/improvement/submission_v6_neural.csv
python pixel_reference.py --root "$DATASET_ROOT" --submission runs/improvement/submission_v6_neural.csv --similarity 0.995 --margin 0.05 --output runs/improvement/submission_v6_pixel.csv
python exact_references.py --root "$DATASET_ROOT" --submission runs/improvement/submission_v6_pixel.csv --output runs/improvement/submission_attention_v6.csv
```

Вклады моделей равны. Внутри каждой модели веса letterbox, center crop и stretch составляют 0,375, 0,375 и 0,25. Используются beam size 8, ограничение по формату номера и MBR по расстоянию Левенштейна. После нейросети применяются пиксельные совпадения с порогом 0,995 и margin 0,05, затем точные RGB-совпадения с согласованной разметкой.

На grouped validation до full-data обучения выбранный TTA дал 129 символьных ошибок на 3 506 кадрах: среднее расстояние 0,036794 и exact match 97,55%. После full-data обучения прежняя validation входит в train; отдельной независимой локальной оценки окончательных весов нет. Публичная оценка 0,029 получена отправленным файлом v6 и не является обещанием результата повторного обучения.

Хеши исходных checkpoints и отправленного CSV сохранены в `results/selected_inference.json`. Самих checkpoints в репозитории нет; указанные пути создаются командами обучения.
