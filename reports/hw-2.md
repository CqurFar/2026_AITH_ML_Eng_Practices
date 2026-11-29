# ДЗ 2. Версионирование данных

## Что сделано

1. `get_data` — загружает датасет с Kaggle и сохраняет его как DVC output.
2. `prepare` — аудит, метаданные, группы дубликатов, карта классов, фолды и uint8 cache.
3. Данные хранятся в DVC remote `storage`.
4. Теги `data-v1` и `data-v2` фиксируют версии исходных и подготовленных данных.

## Данные

- Источник: [Kaggle — Humpback Whale Identification](https://www.kaggle.com/competitions/humpback-whale-identification/data)
- Признаки: RGB-изображения хвостовых плавников.
- Таргет: `Id`; `new_whale` — неизвестный кит.
- Исходные данные: 25361 train JPEG, 7960 test JPEG, 2 CSV.
- Подготовленные данные: 25361 HWC `uint8` тензоров `256×512` и метаданные.

## Pipeline

```mermaid
flowchart LR
    K["Kaggle"] --> G["get_data<br/>src/data/get_data.py"]
    G --> RAW[("data/raw/<br/>CSV · train/ · test/")]
    RAW --> A["Аудит<br/>CSV · файлы · SHA-256"]
    A --> M["Метаданные<br/>ориентация EXIF · RGB<br/>хэш пикселей · dHash"]
    M --> D["Дубликаты и folds<br/>seed=42 · 3 folds"]
    D --> B["Bake<br/>EXIF → RGB → resize → padding"]
    B --> PROC[("data/processed/<br/>метаданные · train/*.npy")]
```

`prepare` выполняет:

- проверку CSV, набора файлов и читаемости изображений;
- ориентацию EXIF и преобразование в RGB;
- SHA-256 файлов и хэш декодированных пикселей с размерами изображения;
- dHash и поиск точных и почти дубликатов;
- детерминированные folds: `seed=42`, `n_folds=3`;
- билинейный resize с сохранением пропорций;
- центрированное заполнение до `256×512`;
- сохранение HWC `uint8` тензоров без нормализации и аугментаций.

Нормализация `float32/255` и ImageNet normalization выполняются во время обучения. Случайные augmentations не входят в DVC output.

## Remote

`storage` — локальное файловое хранилище. В `.dvc/config` указан относительный путь по умолчанию; для своей машины URL переопределяется в `.dvc/config.local`. Секретов нет.

```bash
uv run --locked dvc remote modify --local storage url "$HOME/.dvc/remotes/humpback-whale" # путь к DVC remote
uv run --locked dvc remote list                                                           # проверка remote
```

## Status

```bash
uv run --locked dvc status                    # состояние pipeline
uv run --locked dvc status --cloud -r storage # синхронизация с remote
```

В чистом клоне:

```text
Data and pipelines are up to date.
Cache and remote 'storage' are in sync.
```

## Восстановление версий

Используйте отдельные клоны.

```bash
git clone --branch data-v1 <repo> hw2-v1                                                  # клон версии с исходными данными
cd hw2-v1                                                                                 # переход в клон data-v1
uv sync --locked                                                                          # зависимости
uv run --locked dvc remote modify --local storage url "$HOME/.dvc/remotes/humpback-whale" # путь к DVC remote
uv run --locked dvc pull -r storage                                                       # восстановление исходных данных
find data/raw/humpback-whale-identification -type f | wc -l                               # количество исходных файлов
test ! -d data/processed/humpback-whale-identification                                    # подготовленных данных нет

cd ..                                                                                     # возврат в родительский каталог
git clone --branch data-v2 <repo> hw2-v2                                                  # клон версии с исходными и подготовленными данными
cd hw2-v2                                                                                 # переход в клон data-v2
uv sync --locked                                                                          # зависимости
uv run --locked dvc remote modify --local storage url "$HOME/.dvc/remotes/humpback-whale" # путь к DVC remote
uv run --locked dvc pull -r storage                                                       # восстановление всех данных
find data/raw/humpback-whale-identification -type f | wc -l                               # количество исходных файлов
find data/processed/humpback-whale-identification -type f | wc -l                         # количество подготовленных файлов
```

| Тег | Исходные | Подготовленные |
|---|---:|---:|
| `data-v1` | 33323 | отсутствуют |
| `data-v2` | 33323 | 25367 |

MD5 из `dvc.lock`:

```text
data-v1 исходные:     cbd4b783db6ceab06b66d1a5b334e085.dir
data-v2 исходные:     cbd4b783db6ceab06b66d1a5b334e085.dir
data-v2 подготовленные: 0b5208d911f0eb0d4873a9f03e465ff7.dir
```

## Воспроизводимость

В новом клоне нет каталогов `data/raw/humpback-whale-identification` и `data/processed/humpback-whale-identification`.

```bash
git clone <repo> hw2-rebuild                                                              # чистый клон
cd hw2-rebuild                                                                            # переход в чистый клон
uv sync --locked                                                                          # зависимости
uv run --locked dvc remote modify --local storage url "$HOME/.dvc/remotes/humpback-whale" # путь к DVC remote
uv run --locked kaggle auth login                                                         # авторизация на Kaggle
test ! -d data/raw/humpback-whale-identification                                          # исходных данных нет
test ! -d data/processed/humpback-whale-identification                                    # подготовленных данных нет
uv run --locked dvc repro --force --no-run-cache                                          # сборка без кэша запусков
uv run --locked dvc status                                                                # проверка результата
uv run --locked dvc push -r storage                                                       # загрузка результата в remote
find data/raw/humpback-whale-identification -type f | wc -l                               # количество исходных файлов
find data/processed/humpback-whale-identification -type f | wc -l                         # количество подготовленных файлов
```

Ожидаемый результат:

```text
исходные файлы: 33323
подготовленные файлы: 25367
MD5 исходных: cbd4b783db6ceab06b66d1a5b334e085.dir
MD5 подготовленных: 0b5208d911f0eb0d4873a9f03e465ff7.dir
```

## Трассируемость

```bash
git log --oneline --reverse -- dvc.yaml dvc.lock # история DVC-метаданных
git show data-v1:dvc.lock                        # lock-файл версии с исходными данными
git show data-v2:dvc.lock                        # lock-файл версии с исходными и подготовленными данными
uv run --locked dvc status                       # текущее состояние
```

Изменения исходных и подготовленных данных фиксируются в `dvc.lock`, а Git tags связывают их с конкретными коммитами.

## Скриншоты

![Console](../assets/hw-2%20Console.png)
