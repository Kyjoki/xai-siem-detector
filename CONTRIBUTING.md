# Как работаем с репозиторием

## Установка

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,ml,app]"
pre-commit install
```

## Как вносить изменения (без Pull Request)

Каждая задача — в своей ветке от свежего `main`:

```bash
git switch main && git pull
git switch -c feat/short-name      # feat/ fix/ exp/ docs/ chore/
# ... работа, коммиты ...
git push -u origin feat/short-name
```

Дальше всё делает GitHub Actions (`.github/workflows/ci.yml`):

1. `lint` (ruff) и `test` (pytest на Python 3.11 и 3.12).
2. Если всё зелёное — ветка **автоматически вливается в `main`** и удаляется.
3. Если проверки красные — в `main` ничего не попадает. Исправьте и запушьте снова.
4. Если конфликт с `main` — `git pull origin main` в своей ветке, решите конфликт, запушьте.

После мержа: `git switch main && git pull`.

Перед push полезно проверить локально: `ruff check . && ruff format --check . && pytest`.

## Коммиты

Формат: `<type>: <описание>` — `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `exp`.

## Данные и модели

- UNSW-NB15 лежит в `data/raw/` и в git не попадает (см. `data/README.md`).
- Веса моделей сохраняются в `models/` — тоже вне git.
- Ноутбуки — в `notebooks/`, output очищается pre-commit-хуком `nbstripout`.
