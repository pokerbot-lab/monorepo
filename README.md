# VR-Deep PDCFR+ · Spin & Gold 3-Max ×4

Офлайн-тренер для трёхместного покера. Лига обучает три независимые стратегии (`A1`, `A2`, `A3`) и один общий критик `Q`. Игровой снимок агента — пара сетей `R/r` из одной **подтверждённой** итерации. Для игры не нужны ни `Q`, ни разведка, ни усреднённая сеть `Π`.

**Действующий прогон:** `vr-spin3x4-league-v17-20261204`, seed `20261201`. Ревизия 18 изменила обучение `r`, ревизия 19 — `R` (6 эпох, `lr=7.5e-5`), ревизия 20 добавляет признаки готовой руки для `R/r/Π`, точные терминальные метки и отдельную эпоху replay `Π`. Базовый снимок — `vr-spin3x4-fresh-v14-20261203` I122. После локальной итерации `I` получается политика `σ(122 + I + 1)`.

| Компонент | Назначение |
|---|---|
| `cmd/pokerlab-vr`, `internal/vrrun` | Go-координатор, восстановление, экспорт и независимая арена |
| [`poker-core`](https://github.com/pokerbot-lab/poker-core), `internal/vr`, [`config/spin3x4-vr.json`](config/spin3x4-vr.json) | Правила с точными часами блайндов, турниры, сбор траекторий и цели |
| `neural_agent/vr` | PyTorch-воркер: инференс, обучение и CPU-проверка |
| [`compose.yaml`](compose.yaml) | PostgreSQL и MinIO для журнала, весов и replay; Prometheus и Grafana текущей лиги |

### Документация проекта

| Если нужно понять… | Открыть |
|---|---|
| Как из турнира получается одна строка обучения, как работают traversal, backup, `R/r/Q/Π`, loss и AdamW | [Алгоритм обучения: от расписания до фита](docs/training.md) |
| Как на I200 обучить одну `Π` на общем корпусе A1+A2+A3 и получить игровой `model.pt` | [Скрипт и инструкция выпуска Π](docs/pi-release-i200.md) |
| Какие карты и ставки видны игроку, как устроен Transformer, что передают Go и Python и как восстановить состояние | [Сети, входы и долговечное состояние](docs/networks-and-data.md) |
| Что мы изменили относительно arXiv:2511.08174, зачем и с каким результатом | [Реестр отличий от VR-DeepPDCFR+](docs/paper-differences.md) |
| Как поднять хранилище, возобновить лигу или проверить точный рестарт | [Эксплуатация](docs/operations.md) · [Мониторинг](monitoring/README.md) |
| Как экспортировать ученика, провести арену и читать отчёты | [Рецепт и независимая оценка](docs/vr-selfplay.md) |

Точный префлоп-расчёт v21 оставлен только для воспроизведения отрицательного офлайн-пилота. Лига продолжает обучение на v20. Как отдельно проверить цену колла, симметрию кресел и прогнозы `Q` — в [рецепте HU-пилота](docs/vr-selfplay.md#пилот-входов-hu-и-аудит-критика).

### Сборка и проверка

Игровой движок, формирование наблюдений, диапазоны, WTA, поиск и решатель
ривера поставляются модулем `github.com/pokerbot-lab/poker-core` из `go.mod`.
Для загрузки закрытого модуля нужен доступ к репозиторию. Вариант для SSH:

```bash
export GOPRIVATE="${GOPRIVATE:+$GOPRIVATE,}github.com/pokerbot-lab/*"
git config --global url."git@github.com:pokerbot-lab/".insteadOf https://github.com/pokerbot-lab/
go mod download
```

Для `docker compose build hawk-api` нужен SSH-агент и проверенный ключ
`github.com` в `~/.ssh/known_hosts`. BuildKit монтирует их на шаг загрузки
зависимостей. Локальный checkout библиотеки для штатной сборки не требуется.
Для одновременной разработки двух модулей можно создать `go.work` в их
родительской директории: `go work init ./pokerlab ./poker-core`.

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
