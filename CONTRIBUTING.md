# Как работаем с репозиторием

## Установка

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,ml,app]"
pre-commit install
```

## Ветки

- `main` защищена: прямые push запрещены, только через Pull Request.
- Новая ветка от свежего `main` на каждую задачу:
  - `feat/...` — новая функциональность (`feat/lstm-model`)
  - `fix/...` — исправление
  - `exp/...` — эксперимент / ноутбук
  - `docs/...`, `chore/...` — документация, настройка

```bash
git switch main && git pull
git switch -c feat/short-name
```

## Коммиты

Формат: `<type>: <описание>` — `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `exp`.

## Pull Request

1. Перед PR: `git fetch && git rebase origin/main`, затем `ruff check . && pytest`.
2. Откройте PR в `main`, заполните шаблон.
3. Мерж только когда CI зелёный (`lint` и `test`) и есть одобрение.
4. Способ мержа — **Squash and merge**: одна задача = один коммит в `main`.
   Ветка удаляется автоматически.

## Данные и модели

- UNSW-NB15 лежит в `data/raw/` и в git не попадает (см. `data/README.md`).
- Веса моделей сохраняются в `models/` — тоже вне git.
- Ноутбуки — в `notebooks/`, output очищается pre-commit-хуком `nbstripout`.
