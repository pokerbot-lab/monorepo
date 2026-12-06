# VR-Deep PDCFR+ · Spin & Gold 3-Max ×4

Офлайн-тренер для трёхместного покера. Лига обучает три независимые стратегии (`A1`, `A2`, `A3`) и один общий критик `Q`. Игровой снимок агента — пара сетей `R/r` из одной **подтверждённой** итерации. Для игры не нужны ни `Q`, ни разведка, ни усреднённая сеть `Π`.

**Действующий прогон:** `vr-spin3x4-league-v17-20261204`, seed `20261201`. Номер прогона остаётся **v17**; **18** — ревизия плана с обновлённым обучением `r`, а не новый прогон. Базовый снимок — `vr-spin3x4-fresh-v14-20261203` I122. После локальной итерации `I` получается политика `σ(122 + I + 1)`.

| Компонент | Назначение |
|---|---|
| `cmd/pokerlab-vr`, `internal/vrrun` | Go-координатор, восстановление, экспорт и независимая арена |
| `internal/poker`, `internal/vr`, [`config/spin3x4-vr.json`](config/spin3x4-vr.json) | Правила с точными часами блайндов, турниры, сбор траекторий и цели |
| `neural_agent/vr` | PyTorch-воркер: инференс, обучение и CPU-проверка |
| [`compose.vr-storage.yaml`](compose.vr-storage.yaml) | PostgreSQL: журнал итераций и планов; MinIO: веса, AdamW, шарды и replay |
| [`compose.vr-monitoring.yaml`](compose.vr-monitoring.yaml) | Prometheus и Grafana текущей лиги |

### Сборка и проверка

Из корня репозитория, Go 1.25+ и Python с совместимым PyTorch:

```bash
mkdir -p bin
go build -o bin/pokerlab-vr ./cmd/pokerlab-vr
python3 -m venv .venv
# Для CPU; для CUDA установите соответствующую сборку PyTorch.
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
go test ./...
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest discover -s neural_agent -t .
```

`bin/pokerlab-vr recipe` печатает исходный профиль v17 без подключения к хранилищу. Применённый план конкретной итерации хранится в PostgreSQL. Для точного продолжения используйте то же окружение, что при создании чекпойнта. На действующем узле это Python 3.13 и `torch 2.15.0+cu132`; инструкция установки CPU выше — для локальной проверки, а не замены этого окружения.

### Текущий статус

```bash
curl -fsS http://127.0.0.1:8806/status | python3 -c \
  'import json,sys; s=json.load(sys.stdin); print(s["run"], "committed:", s["committed"], "iteration:", s["iteration"], s["phase"])'
```

[Тренер](http://127.0.0.1:8806/) · [Арена](http://127.0.0.1:8804/) · [Grafana](http://127.0.0.1:3001/). Это локальные адреса узла обучения. `committed` — номер готового снимка для экспорта. `iteration` во время сбора или фита ещё не является игровым снимком.

* **[Эксплуатация](docs/operations.md)** — подготовка хранилища, новый запуск от v14, возобновление существующей v17 и проверка рестарта в изоляции.
* **[Рецепт и оценка](docs/vr-selfplay.md)** — что именно обучается, экспорт A1/A2, турнирная арена и независимая проверка `R/r`.
