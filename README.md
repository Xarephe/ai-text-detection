# Человек или нейросеть?

Обнаружение сгенерированных текстов на русском языке (бинарная задача [RuATD 2022](https://www.kaggle.com/competitions/ruatd-2022-bi)).

| Подход | Valid accuracy | Test private |
|---|---|---|
| TF-IDF + LogReg | 0.7100 | 0.71264 |
| ruRoBERTa-large (seed 1) | 0.8243 | 0.81873 |
| ruRoBERTa-large (seed 2) | 0.8261 | – |
| ruRoBERTa-large (seed 3) | 0.8287 | – |
| RuBERT-base | 0.8131 | 0.80221 |
| ruBERT-large | 0.8005 | 0.79570 |
| XLM-R-base | 0.7977 | 0.79508 |
| A: TF-IDF + ruRoBERTa + RuBERT | 0.8347 | 0.82864 |
| A + XLM-R | 0.8337 | 0.82883 |
| A + ruBERT-large | 0.8362 | 0.82948 |
| **A + ruBERT-large + ruRoBERTa seed 2, 3** (выбрано кросс-валидацией на валидации) | **0.8377** | **0.83100** |
| Лучший результат соревнования (MSU) | | 0.82995 |

Наш результат выше лучшего опубликованного на 0.00105. Это меньше стандартной ошибки (около 0.002), поэтому разница статистически не значима.

Оценки Kaggle (отправки после окончания соревнования):

![Kaggle](report/kaggle_scores.jpg)

## Разметка признаков
`annotation/ruatd_signs.csv`: 300 текстов валидации с видимым признаком машинного текста и вердиктом. Разметка сделана языковой моделью (Claude), не людьми, вслепую относительно меток. Воспроизведение метрик:

```bash
python scripts/sample_annotation.py
python src/baseline.py
python scripts/evaluate_annotation.py
```

## Запуск
Данные соревнования в репозиторий не входят: скачайте их с Kaggle (нужно принять правила).

- **Google Colab:** открыть `notebooks/ruatd_colab.ipynb`, загрузить `ruatd-2022-bi.zip`, выбрать GPU, Run all.
- **Kaggle:** `notebooks/ruatd_kaggle.ipynb`; запуски с seed 2 и 3: `notebooks/ruroberta_seeds_kaggle.ipynb`.
- **Локально:** распаковать архив в `data/`, затем

```bash
pip install -r requirements.txt
python src/baseline.py
python src/train.py --name ruroberta --epochs 2
python src/train.py --name rubert --model DeepPavlov/rubert-base-cased --lr 2e-5 --epochs 2
python src/train.py --name xlmr --model xlm-roberta-base --lr 2e-5 --epochs 2
python src/train.py --name rubertlarge --model ai-forever/ruBert-large --lr 1e-5 --epochs 2 --seed 1
python src/train.py --name ruroberta_s2 --epochs 2 --seed 2
python src/train.py --name ruroberta_s3 --epochs 2 --seed 3
python scripts/compare_ensembles.py
python src/predict.py "Ваш текст"
```

Файлы `submission_*.csv` отправляются на Kaggle для оценки на тесте.

## Структура
`src/` — код, `notebooks/` — ноутбуки, `report/` — отчёт, `scripts/make_notebook.py` — сборка ноутбуков из `src/`, `scripts/compare_ensembles.py` — выбор объединения по кросс-валидации (`results/final.json`).

## Авторы
- **Akzhol Amirkhan:** выбор темы, запуск обучения моделей в Google Colab, решения по ходу работы, подготовка проекта к сдаче.
- **Ramazan Meirambekuly:** помощь с датасетом и выбором модели.
- **Adilet Yerbolatuly:** помощь в развитии модели и улучшении результата, чтобы превзойти первое место соревнования.

Код, часть запусков, отправка ответов на Kaggle, разметка 300 текстов и черновик отчёта подготовлены с помощью языковой модели Claude (Anthropic).
