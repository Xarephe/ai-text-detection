# Человек или нейросеть?

**Обнаружение сгенерированных текстов на русском языке, соревнование [RuATD 2022](https://www.kaggle.com/competitions/ruatd-2022-bi).**
Итоговый проект курса NLP, осень 2026. Авторы: Akzhol Amirkhan, Ramazan Meirambekuly, Adilet Yerbolatuly.

📄 **[Отчёт (PDF)](report/report.pdf)** · 🗂 [Описание данных](DATASET_CARD.md) · 📊 [Результаты](results/) · 📓 [Ноутбуки](notebooks/)

## Главное
- **Результат: accuracy 0.83100** на закрытом тесте. У первого места соревнования (MSU) 0.82995, у baseline организаторов 0.79666.
- **Решение:** шесть моделей (TF-IDF, ruRoBERTa-large × 3, ruBERT-large, RuBERT) и логистическая регрессия поверх их вероятностей.
- **Вывод:** трудность создают короткие тексты. До 50 слов accuracy равна 0.803, на более длинных 0.999, но длинные машинные тексты выдают себя форматом.

> Преимущество 0.00105 меньше стандартной ошибки (около 0.002) и статистически не значимо. Отправки сделаны после окончания соревнования, поэтому в таблице лидеров их нет.

![Результаты](report/figures/results.png)

## Как устроено решение
```mermaid
flowchart LR
    T[Текст] --> A[TF-IDF + LogReg]
    T --> B[ruRoBERTa-large<br/>seed 1, 2, 3]
    T --> C[ruBERT-large]
    T --> D[RuBERT-base]
    A --> M[Логистическая регрессия<br/>по логитам]
    B --> M
    C --> M
    D --> M
    M --> R{Человек или машина}
```

1. **Базовая модель.** TF-IDF по словам и символам с логистической регрессией показывает, сколько можно получить без нейросетей.
2. **Дообучение.** Каждый трансформер учится 2 эпохи. Нижние слои меняются медленнее верхних (коэффициент 0.95 на слой). Лучшая эпоха выбирается на валидации.
3. **Объединение.** Модели ошибаются на разных текстах, поэтому вместе они точнее. Логистическая регрессия на валидации подбирает вес каждой.
4. **Выбор состава.** Семь вариантов сравниваются повторной кросс-валидацией 5×5. Тест в выборе не участвует.

## Результаты
| Подход | Valid | Test private | Test public |
|---|---:|---:|---:|
| TF-IDF + LogReg | 0.7100 | 0.71264 | 0.70582 |
| XLM-R-base | 0.7977 | 0.79508 | 0.79628 |
| ruBERT-large | 0.8005 | 0.79570 | 0.79867 |
| RuBERT-base | 0.8131 | 0.80221 | 0.80744 |
| ruRoBERTa-large, seed 1 | 0.8243 | 0.81873 | 0.82501 |
| ruRoBERTa-large, seed 2 | 0.8261 | – | – |
| ruRoBERTa-large, seed 3 | 0.8287 | – | – |
| A: TF-IDF + ruRoBERTa + RuBERT | 0.8347 | 0.82864 | 0.83313 |
| A + XLM-R | 0.8337 | 0.82883 | 0.83335 |
| A + ruBERT-large | 0.8362 | 0.82948 | 0.83502 |
| **A + ruBERT-large + ruRoBERTa seed 2, 3** | **0.8377** | **0.83100** | **0.83651** |
| *MSU, 1-е место* | | *0.82995* | |

Valid у объединений немного завышен, потому что веса подобраны на той же выборке. Честная оценка: тест. Подтверждение: [все девять отправок на Kaggle](report/kaggle_scores.jpg).

## Анализ ошибок
![Ошибки](report/figures/errors.png)

- **Длина:** от 0.735 на текстах до 5 слов до 0.999 на текстах длиннее 50 слов.
- **Особенность данных:** 96.7% длинных машинных текстов содержат перевод строки, у человеческих таких 6.3%. Одно это правило даёт на длинных текстах 0.952.
- **Уверенность:** при уверенности от 0.9 верны 98.0% ответов.
- **Предел объединения:** на 4.9% текстов ошибаются все шесть моделей сразу.

## Запуск
Скачайте данные с [Kaggle](https://www.kaggle.com/competitions/ruatd-2022-bi/data) (нужно принять правила) и распакуйте в `data/`.

**Повторить объединение и анализ без GPU.** Вероятности моделей уже лежат в `results/`:
```bash
pip install -r requirements.txt
python scripts/compare_ensembles.py
python scripts/error_analysis.py
```

**Обучить модели заново** (нужна видеокарта):
```bash
python src/baseline.py
python src/train.py --name ruroberta --epochs 2
python src/train.py --name rubert --model DeepPavlov/rubert-base-cased --lr 2e-5 --epochs 2
python src/train.py --name xlmr --model xlm-roberta-base --lr 2e-5 --epochs 2
python src/train.py --name rubertlarge --model ai-forever/ruBert-large --lr 1e-5 --epochs 2 --seed 1
python src/train.py --name ruroberta_s2 --epochs 2 --seed 2
python src/train.py --name ruroberta_s3 --epochs 2 --seed 3
```
Проверить свой текст после обучения: `python src/predict.py "Ваш текст"`.

**В облаке:** [`ruatd_colab.ipynb`](notebooks/ruatd_colab.ipynb) для Google Colab, [`ruatd_kaggle.ipynb`](notebooks/ruatd_kaggle.ipynb) и [`ruroberta_seeds_kaggle.ipynb`](notebooks/ruroberta_seeds_kaggle.ipynb) для Kaggle.

**Собрать отчёт:** `cd report && tectonic main.tex`

## Файлы
| Путь | Что внутри |
|---|---|
| [`src/train.py`](src/train.py) | дообучение трансформера |
| [`src/baseline.py`](src/baseline.py) | TF-IDF с логистической регрессией |
| [`src/predict.py`](src/predict.py) | ответ для одного текста |
| [`scripts/compare_ensembles.py`](scripts/compare_ensembles.py) | выбор состава объединения |
| [`scripts/error_analysis.py`](scripts/error_analysis.py) | анализ ошибок и графики |
| [`scripts/evaluate_annotation.py`](scripts/evaluate_annotation.py) | проверка разметки 300 текстов |
| [`results/`](results/) | метрики и вероятности всех моделей |
| [`annotation/`](annotation/) | разметка признаков, сделана моделью Claude |
| [`report/`](report/) | отчёт: PDF, LaTeX, графики |

## Авторы
- **Akzhol Amirkhan:** выбор темы, запуск обучения моделей в Google Colab, решения по ходу работы, подготовка проекта к сдаче.
- **Ramazan Meirambekuly:** помощь с датасетом и выбором модели.
- **Adilet Yerbolatuly:** помощь в развитии модели и улучшении результата, чтобы превзойти первое место соревнования.

Код, часть запусков, отправка ответов на Kaggle, разметка 300 текстов и черновик отчёта подготовлены с помощью языковой модели Claude (Anthropic).
