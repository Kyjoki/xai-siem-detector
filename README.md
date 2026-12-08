<div align="center">

# 🛡️ XAI-IDS-SIEM

**Объяснимый модуль обнаружения вторжений для SIEM**

*Explainable deep-learning intrusion detection with SHAP explanations, robustness evaluation and a Streamlit dashboard*

[![CI](https://github.com/Kyjoki/xai-siem-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Kyjoki/xai-siem-detector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![SHAP](https://img.shields.io/badge/XAI-SHAP-8A2BE2)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

---

## 🎯 Проблема

SIEM-системы генерируют тысячи алертов, а модели машинного обучения, которые их создают,
работают как **«чёрный ящик»**. Аналитик SOC не понимает, почему событие помечено как атака,
перестаёт доверять системе и тратит время на ложные срабатывания.

## 💡 Решение

Модуль, который **не только обнаруживает** атаки в сетевом трафике с помощью глубокого обучения,
но и **объясняет каждое своё решение**.

| | Направление | Что делаем |
|---|---|---|
| 🔍 | **Детекция** | Обучаем и сравниваем MLP, LSTM, Transformer и автоэнкодер на датасете UNSW-NB15 |
| 🧠 | **Объяснимость (XAI)** | SHAP показывает, какие признаки трафика повлияли на решение по каждому алерту |
| 🛡️ | **Устойчивость** | Проверяем модели и их объяснения при шуме и adversarial-атаках (FGSM) |
| 📊 | **Прототип** | Streamlit-дашборд: поток событий, алерты и объяснения к ним |

> **Research question.** Какая DL-модель лучше обнаруживает атаки и насколько стабильны
> её SHAP-объяснения на зашумлённых и adversarial-данных?

## 🏗️ Как это работает

```mermaid
flowchart LR
    A[(UNSW-NB15<br/>сетевой трафик)] --> B[Предобработка<br/>и признаки]
    B --> C{DL-модели<br/>MLP · LSTM ·<br/>Transformer · AE}
    C --> D[Алерт:<br/>атака / норма]
    C --> E[SHAP<br/>объяснение]
    F[Шум и FGSM] -.проверка устойчивости.-> C
    F -.стабильность объяснений.-> E
    D --> G[📊 Streamlit-дашборд<br/>для аналитика SOC]
    E --> G
```

## 🗺️ План работ

- [x] Репозиторий, CI и правила работы
- [ ] Загрузка и предобработка UNSW-NB15
- [ ] Модели: MLP, LSTM, Transformer, автоэнкодер
- [ ] Сравнение моделей по метрикам детекции
- [ ] SHAP-объяснения для алертов
- [ ] Устойчивость: шум и FGSM, стабильность объяснений
- [ ] Streamlit-дашборд
- [ ] Model card и итоговый отчёт

## 📦 Результат

- ✅ Работающий прототип для аналитика SOC
- 📈 Сравнительный анализ DL-моделей
- 🔬 Оценка надёжности объяснений
- 📝 Model card

## 📁 Структура

```
src/xai_ids/   код пакета (данные, модели, XAI, устойчивость)
app/           Streamlit-дашборд
notebooks/     эксперименты
data/          датасет (вне git, см. data/README.md)
reports/       результаты, графики, model card
tests/         тесты
```

## 🚀 Быстрый старт

```bash
git clone https://github.com/Kyjoki/xai-siem-detector.git
cd xai-siem-detector
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -e ".[dev,ml,app]"
pytest
```

Как вносить изменения (push в ветку → CI → автомерж в `main`) — в [CONTRIBUTING.md](CONTRIBUTING.md).

## 👥 Авторы

Группа **CS-2409**

| | Студент |
|---|---|
| 👤 | Kaiyrzhan Rauan |
| 👤 | Tsoy Maksim |

## 📄 Лицензия

[MIT](LICENSE)
