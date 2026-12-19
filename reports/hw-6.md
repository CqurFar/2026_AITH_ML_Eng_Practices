# ДЗ 6. Документация Quarto

## Что сделано

Собран сайт документации проекта на Quarto в `docs/`:

- `index.qmd`: главная страница с обзором проекта и этапов HW-1…HW-5
- `task-data.qmd`: задача, данные, версии `data-v1`/`data-v2`, подготовка и EDA с графиками
- `setup.qmd`: установка, быстрый smoke-старт и полный путь обучения на реальных данных
- `results.qmd`: таблица HW-3 и графики: кривые обучения, основные метрики, MAP@5 по группам
- `development.qmd`: `DVC`, `MLflow`, `GitLab Runner`, проверки и сборка сайта
- `styles.scss`: типографика и оформление таблиц/подписей
- `assets/figures/`: статические графики EDA и HW-3, не зависящие от `artifacts/`

Сайт: https://cqurfar.github.io/2026_AITH_ML_Eng_Practices/

## Настройка Quarto

`docs/_quarto.yml` описывает website-проект:

- `project.type: website`, `project.output-dir: _site`
- `website.navbar`: ссылки на `task-data.qmd`, `setup.qmd`, `results.qmd`, `development.qmd`
- `format.html.theme: [cosmo, styles.scss]`, оглавление справа
- `lang: ru`, подписи рисунков и таблиц на русском

Публикация настроена в `.github/workflows/pages.yml`. При пуше в `main` или `hw-6` (или вручную через `workflow_dispatch`) сайт собирается и публикуется в ветку `gh-pages`

## Команды

```bash
quarto render docs      # Сборка сайта
quarto preview docs     # Локальный просмотр
```

Готовый сайт после сборки лежит в `docs/_site/index.html`

## Скриншоты

![Что показал EDA](../assets/hw-6%20QMD-02.png)

![Установка и запуск](../assets/hw-6%20QMD-03.png)
