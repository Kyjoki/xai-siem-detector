# XAI-IDS-SIEM

Объяснимый модуль обнаружения вторжений для SIEM.

[![CI](https://github.com/Kyjoki/xai-siem-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Kyjoki/xai-siem-detector/actions/workflows/ci.yml)

**Проблема.** SIEM выдаёт тысячи алертов, а ML-модели работают как «чёрный ящик»:
аналитик SOC не понимает, почему событие помечено как атака, и перестаёт доверять системе.

**Решение.** Модуль, который обнаруживает атаки в сетевом трафике с помощью глубокого
обучения и объясняет каждое своё решение.

## Что делается

- **Детекция** — MLP, LSTM, Transformer и автоэнкодер на датасете UNSW-NB15
- **Объяснимость** — SHAP: какие признаки трафика повлияли на каждый алерт
- **Устойчивость** — поведение моделей и объяснений при шуме и adversarial-атаках (FGSM)
- **Прототип** — Streamlit-дашборд: поток событий, алерты и объяснения к ним

**Research question:** какая DL-модель лучше обнаруживает атаки и насколько стабильны
её SHAP-объяснения на зашумлённых и adversarial-данных?

**Результат:** прототип, сравнительный анализ моделей, оценка надёжности объяснений, model card.

## Авторы

Группа **CS-2409**:

- Kaiyrzhan Rauan
- Tsoy Maksim

## Структура

```
src/xai_ids/   код пакета (данные, модели, XAI, робастность)
app/           Streamlit-дашборд
notebooks/     эксперименты
data/          датасет (вне git, см. data/README.md)
reports/       результаты, графики, model card
tests/         тесты
```

## Быстрый старт

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[dev,ml,app]"
pytest
```

Как вносить изменения (push в ветку → CI → авто-мерж в main) — в [CONTRIBUTING.md](CONTRIBUTING.md).
