# Music Recommendation Semantics

Сontent-based рекомендации музыки на небольшом открытом датасете

**[Открыть ноутбук](music_recommendation_semantics.ipynb)**

## Инструменты

`Python`, `pandas`, `numpy`, `librosa`, `torch`, `transformers`, `scikit-learn`, `umap-learn`, `matplotlib`, `seaborn`. 

## Что сделано

- 80 треков из FMA: 8 жанров по 10 треков, 30-секундные mp3.
- Признаки: DSP (39), CLAP-эмбеддинги (512), настроение (14/9 классов), 7 контекстов, 8 атмосфер, инструментальность, темп и энергия.
- EDA: распределения, корреляции, выбросы, ограничения.
- Similarity: CLAP, DSP, semantic profile и hybrid; оценка `P@1`/`P@5`.
- UMAP, примеры top-5 рекомендаций и выводы.

## Результаты

| Представление | Genre P@5 | Mood P@5 | Context P@5 |
|---|---:|---:|---:|
| Random | 0.114 | 0.091 | 0.208 |
| CLAP | 0.170 | 0.118 | 0.277 |
| DSP | 0.175 | 0.150 | 0.225 |
| Semantic | 0.145 | 0.167 | 0.653 |
| **Hybrid** | **0.195** | **0.180** | 0.450 |

