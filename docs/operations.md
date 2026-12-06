# Запуск и восстановление

Все команды выполняются из корня репозитория. Docker Compose обслуживает хранилище и мониторинг. Координатор — отдельный Go-процесс, воркер — отдельный Python-процесс (CUDA для обучения, CPU для арены).

## 1. Хранилище

**На уже работающем узле** сервисы и тома существуют; для чтения статуса или экспорта не нужно заново поднимать Compose. На **новом** узле задайте `VR_POSTGRES_PASSWORD` и `VR_MINIO_PASSWORD`, затем:

```bash
docker compose -f compose.vr-storage.yaml up -d
docker compose -f compose.vr-monitoring.yaml up -d
```

Проекты `pokerlab-vr-storage` и `pokerlab-vr-monitoring` сохраняют имена томов развёрнутой системы. PostgreSQL доступен на `127.0.0.1:15488`, MinIO на `127.0.0.1:19088`. Мониторинг использует host networking в Linux: Prometheus `19091`, Grafana `3001`. Имена томов и пути bind mounts перечислены в [описании мониторинга](../monitoring/README.md).

Координатору нужны:

| Переменная | Значение |
|---|---|
| `POKERLAB_POSTGRES_DSN` | DSN базы `pokerlab_vr` на `127.0.0.1:15488`, пользователь `pokerlab_vr` и пароль этой базы |
| `POKERLAB_S3_ENDPOINT` | `http://127.0.0.1:19088` для локального воркера; для удалённого — доступный ему адрес сервиса |
| `POKERLAB_S3_ACCESS_KEY`, `POKERLAB_S3_SECRET_KEY` | Доступ координатора к MinIO |
| `POKERLAB_S3_BUCKET` | **Тот же бакет**, в котором записан прогон и его исходные веса |

На действующем узле эти настройки находятся в `$HOME/.local/state/pokerlab-vr/coordinator.env`, а переменные Compose — в `storage.env` рядом с ним. Они не входят в Git. Координатор выдаёт подписанные ссылки; воркер не получает эти переменные, не подключается к PostgreSQL и не требует общего каталога с весами.

## 2. Существующая v17: возобновление

Ниже — команда **после остановки соответствующего экземпляра**, не второй координатор параллельно работающему. `--resume` читает зафиксированное описание прогона и план незавершённой итерации, продолжает по журналу и проверяет SHA артефактов. Для действующей v17 не передавайте родителя или параметры нового запуска.

```bash
state="$HOME/.local/state/pokerlab-vr"
(
  set -a; . "$state/coordinator.env"; set +a
  exec bin/pokerlab-vr train --league --resume \
    --run vr-spin3x4-league-v17-20261204 --seed 20261201 \
    --rules config/spin3x4-vr.json --worker 127.0.0.1:8805 \
    --admin 127.0.0.1:8806 --scratch "$state/scratch-v17"
)
```

В отдельном терминале, **без окружения координатора**:

```bash
scratch=$(mktemp -d)
python -m neural_agent.vr.worker --api 127.0.0.1:8805 --device cuda --scratch "$scratch"
```

`python` здесь и ниже — интерпретатор подготовленного окружения. В production это четыре `systemd --user` сервиса: `pokerlab-vr-full-v17`, `pokerlab-vr-worker-v17`, `pokerlab-vr-head-arena-v17`, `pokerlab-vr-head-arena-worker-v17`. Они запускаются из отдельного зафиксированного runtime; checkout и слияние в Git сами по себе не обновляют их. Для диагностики: `journalctl --user -u pokerlab-vr-full-v17 -n 40`, `/status` на порту 8806 и `curl -f http://127.0.0.1:19088/minio/health/ready`.

Для удалённого воркера gRPC требует mTLS. Выпуск сертификатов: `bash scripts/worker-pki.sh ./pki DNS:api.private.example`. Передайте `--tls-ca`, `--tls-cert`, `--tls-key` координатору из каталога `api/`, воркеру — из `neural/`. Удалённый воркер должен иметь сетевой доступ к адресу MinIO в подписанных ссылках. Ни ключ CA, ни пароли хранилища ему не требуются.

Для переноса на другой узел нужны **оба** компонента состояния: согласованная копия PostgreSQL и соответствующих объектов MinIO (включая закреплённые веса, актуальный replay и частичные чекпойнты), те же правила и совместимое окружение PyTorch. Один игровой экспорт `R/r` не содержит состояния для `--resume`.

## 3. Отдельный новый прогон от того же родителя

Пустой Docker-стек не включает модели. Для воспроизведения нужны исходная база и SHA-проверяемые объекты v14: I122 (`R/r/Q`) и I50/I100 (`R/r`). Код копирует эти зависимости под именами нового прогона. Используйте **другой run ID**, отдельный scratch и свободные порты:

```bash
(
  set -a; . "$HOME/.local/state/pokerlab-vr/coordinator.env"; set +a
  exec bin/pokerlab-vr train --league --league-clipped --run vr-spin3x4-reproduction \
    --league-parent vr-spin3x4-fresh-v14-20261203 --league-iteration 122 \
    --seed 20261201 --rules config/spin3x4-vr.json \
    --worker 127.0.0.1:8815 --admin 127.0.0.1:8816
)
```

Направьте отдельный воркер на `8815`. Оригинальная v17 стартовала с `8/4` эпохами; для воспроизведения её перехода перезапустите **этот новый прогон** с `--league --resume --league-r-retune-from 18` до запечатывания плана I18, с теми же run ID, seed и портами, без аргументов источника. После запечатывания I18 ревизия восстанавливается из журнала. У уже работающей v17 этот переход давно записан.

## 4. Независимая арена

Для отдельной установки (или при восстановлении остановленных сервисов):

```bash
state="$HOME/.local/state/pokerlab-vr"
(
  set -a; . "$state/coordinator.env"; set +a
  exec bin/pokerlab-vr watch-heads --run vr-spin3x4-league-v17-20261204 \
    --from 1 --out "$state/reports-heads-v17" --policy-reports "$state/reports-policy-v17" \
    --worker 127.0.0.1:8803 --admin 127.0.0.1:8804 --roots 96 \
    --seed 20261202 --quick-blocks 256 --deep-blocks 1024 --deep-every 10
)
```

В отдельном терминале без секретов: `python -m neural_agent.vr.worker --api 127.0.0.1:8803 --device cpu --audit-only --threads 4 --scratch "$(mktemp -d)"`. Арена использует свой брокер; её результаты не подаются в обучение.

## 5. Проверка восстановления без production

`scripts/vr-test-restart.sh /полный/путь/к/python` запускает отдельные временные PostgreSQL и MinIO на динамических loopback-портах, создаёт маленькую CPU-лигу и сравнивает SHA весов непрерывного запуска и запуска с обрывом после долговечного чекпойнта. Нужны Docker, Compose, Go, Python с зависимостями и `curl`. Тест не использует производственные DSN, бакет или тома.
