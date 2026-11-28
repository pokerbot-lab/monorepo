# PokerLab

Офлайн-тренажёр для **Spin & Gold 3‑Max ×4**. Не подключается к покерному клиенту и не играет на деньги.

Единственный режим новых `pokerlab run` — **Chip EV (A) с прямой Advantage**: пять постоянных линий, по одной сети на линию. Траверс останавливается после расчёта целевой раздачи; оценка героя — его стек / 1500. Для игры оценки regret превращаются в вероятности через regret matching, без Strategy-датасета, отдельной `Policy` или усреднения по поколениям. Арена не влияет на обучение. См. [протокол](SUMMARY.md) и [следующие задачи](ROADMAP.md).

## Запуск

Нужны Go 1.25+, Python 3.13, PyTorch, PostgreSQL и MinIO. Локальный пример с CPU-воркером:

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python 'torch==2.15.0' --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
go build -o bin/pokerlab ./cmd/pokerlab

docker compose -f compose.postgres.yaml -f compose.minio.yaml up -d --wait
export POKERLAB_POSTGRES_DSN='postgres://pokerlab:pokerlab-local@127.0.0.1:55432/pokerlab?sslmode=disable'
export POKERLAB_S3_ENDPOINT=http://127.0.0.1:59000
export POKERLAB_S3_ACCESS_KEY=pokerlab
export POKERLAB_S3_SECRET_KEY=pokerlab-minio-local

bin/pokerlab run --from-scratch --device cpu --iterations 1 --roots 64 \
  --width 32 --blocks 1 --steps 8 --optimizer-checkpoint-every 4 --monitor-sample-roots 0
```

Обычный `bin/pokerlab run --device cuda --python .venv-cuda/bin/python` продолжает A/G9 и обучает G10 с batch 128 и 8192 попытками regret-траверса на линию. `--iterations` задаёт абсолютный номер последнего поколения. Не задавайте `--steps`, если нужен штатный график 6144/12288. `bin/pokerlab run -h` перечисляет настройки бюджета, наблюдения и транспорта.

По умолчанию `run` запускает отдельный Go-траверсер и Python-воркер. Можно использовать `--traverser inline` для проверки или `--traverser attach` с отдельной командой `pokerlab traverser` из той же сборки (для прямой `Advantage` нужен протокол v16). Незащищённый gRPC доступен только на loopback; внешним воркерам нужен mTLS. Воркеры получают подписанные ссылки, без учётных данных хранилища.

PostgreSQL хранит план, закоммиченные поколения и SHA-квитанции; MinIO — payload. `pokerlab run --resume run-…` восстанавливает закреплённый рецепт и AdamW внутри прерванного фита. Старые прогоны не мигрируют при `--resume`.

### Продолжение A/G9

```sh
bin/pokerlab run --device cuda --python .venv-cuda/bin/python --dataset-mib 4096 --prepare-only
# Из вывода --prepare-only возьмите новый run ID. Когда GPU свободен:
bin/pokerlab run --resume "$NEW_RUN_ID" --api-restarts 8
```

Источник по умолчанию: A/G9 (`run-568429407`). Для другого источника задайте оба флага `--continue-chip-run` и `--continue-chip-generation`. Если источника нет или квитанции не совпадают, запуск завершится ошибкой, а не начнёт с нуля. Подготовка копирует только пять SHA-проверенных `Advantage` и свежие regret-шарды источника. `--prepare-only` не запускает воркера. Веса `Policy`, optimizer snapshots и Strategy-данные не импортируются. В примере G10 использует `Advantage` G9 для игры всех мест в траверсе, свой replay G9+G10 и 12 288 обновлений AdamW на линию с batch 128. Исходный G9 остаётся в прежнем формате.

## Оценка

Для независимой арены сохраните заранее известный manifest соперника и его SHA:

```sh
bin/pokerlab run --device cuda --python .venv-cuda/bin/python --seed 3518492812 \
  --matched-arena-rival-manifest /path/to/manifest.json \
  --matched-arena-rival-sha256 "$RIVAL_SHA256" --matched-arena-rival-iteration 2
```

Арена сохраняет победителей каждой ротации на 1024 seed-блоках G2/G4/G8. 3‑Max — основной результат, HU отдельно. Доля побед внутри одновременно обучающейся когорты не измеряет общий прогресс.

Аудит реальных весов A/G8 на 14 известных риверах:

```sh
bin/pokerlab audit-decisions --run run-2746769504 --generation 8 > decisions.json
python -m scripts.decision_audit_report decisions.json > decisions.md
```

Для исторического A/G9 используйте `--run run-568429407 --generation 9 --baseline-run run-2746769504 --baseline-generation 8`. Парная внешняя оценка между поколениями: `audit-cohort-holdout --candidate "$NEW_RUN_ID" --iteration 10 --control run-568429407 --control-iteration 9` с отдельным `--seed` и закреплённым независимым соперником (`-h`).

Аудит читает фиксированные контрольные точки и выводит вероятности действий, цену ошибки и массу на уверенно худших действиях. Эталон использует одинаковые скрытые миры для всех действий и заданный сценарий доигрывания check/call; это диагностика, не GTO.

Панель: [127.0.0.1:8787](http://127.0.0.1:8787/), `/api/v1/live`, `/api/v1/stream`, `/metrics`. Наблюдение архивного прогона: `pokerlab monitor --manifest /path/to/manifest.json`. Prometheus и Grafana запускаются через `compose.monitoring.yaml`. Это мониторинг, не источник решений обучения.

Во вкладке **«Траверс»** можно выбрать поколение и одну из пяти сетей `Advantage`. Матрица показывает номера раздач по строкам, улицы по столбцам и суммы в обоих направлениях; проценты считаются от попыток выбранной сети. Сравнение и график показывают ту же линию между поколениями. Таблица появляется после сбора regret, до коммита фитов. Счётчики читаются из SHA-проверенных шардов и сохраняются рядом с manifest в `traversal-coverage-g*.json` до удаления Parquet. Сумма по улицам может превышать число уникальных деревьев.

Матрица — одна таблица на всю ширину экрана. Без сравнения цвет показывает количество деревьев от красного (меньше) к зелёному (больше). При сравнении цвет показывает изменение доли в процентных пунктах: красный — снижение, зелёный — рост, нейтральный — без изменения. Итоги не окрашиваются.

Во вкладке **«Действия»** матрица по контрольным раздачам показывает все четыре улицы и отдельные Fold, Check, Call, размеры рейза и All-in. Можно выбрать поколение, сеть и формат, переключить вероятности сети на фактические частоты, сравнить с предыдущим поколением и посмотреть график выбранного действия по улицам. Проценты считаются от числа решений в строке. При отсутствии наблюдений показывается прочерк, а не 0%.

Под ней — действия в regret-траверсе выбранной линии. Можно смотреть все посещённые действия или раздельно: ходы героя и соперников до цели, сэмплированные ответы соперников в дереве, перебор легальных веток героя. Перебор не является частотой игры. Старые шарды без полных квитанций позволяют восстановить только перебор героя, и только пока сохранены исходные данные. Новые счётчики пишет сам траверсер; они не меняют RNG или метки.

Чтобы подключить обновлённый экран к уже запущенному API без перезапуска обучения, используйте `pokerlab monitor --manifest /path/to/manifest.json --follow 127.0.0.1:8787 --http 127.0.0.1:8788`. Нужен доступ к тому же PostgreSQL и MinIO. Монитор не берёт блокировку прогона и не запускает воркеров; историю можно восстановить из ещё доступных шардов.

## Проверки

```sh
go test -race ./...
go vet ./...
.venv/bin/python -m unittest discover -s . -p 'test_*.py'
.venv/bin/python -m scripts.matched_hand_smoke --binary bin/pokerlab \
  --device cpu --python .venv/bin/python --width 32 --blocks 1 --steps 8 \
  --roots 64
```

Канарейка создаёт отдельный прогон на четыре поколения. Проверяет восстановление AdamW в G2, окно regret replay, 15 живых весов G2–G4, сохранённые SHA и отсутствие `Policy` и Strategy в новом прогоне.

Прежняя реализация и история экспериментов сохранены в коммите `52ca4f3`. Архивы прогонов в PostgreSQL, MinIO и локальных `runs/` не входят в Git.
