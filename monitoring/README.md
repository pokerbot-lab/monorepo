# VR League v17: хранение и мониторинг

Из корня репозитория вся инфраструктура поднимается одним файлом:

| Файл | Проект | Адреса на `127.0.0.1` | Полные имена томов Docker |
| --- | --- | --- | --- |
| `compose.yaml` | `pokerlab` | PostgreSQL `15488`, MinIO S3 `19088`, Prometheus `19091`, Grafana `3001` | `pokerlab-vr-storage_vr-postgres`, `pokerlab-vr-storage_vr-minio`, `pokerlab-vr-monitoring_vr-prometheus-v17`, `pokerlab-vr-monitoring_vr-grafana` |

Для хранилища задайте `VR_POSTGRES_PASSWORD` и `VR_MINIO_PASSWORD` в `.env` рядом с `compose.yaml`. При подключении существующих томов используйте действующие пароли. Проверка конфигурации без вывода секретов и без запуска:

```sh
docker compose config --quiet
```

Запуск и остановка:

```sh
docker compose up -d
docker compose down
```

Не переопределяйте имя проекта (`-p` / `COMPOSE_PROJECT_NAME`), чтобы подключить существующие тома. Относительные bind mounts мониторинга берутся из каталога проекта: `monitoring/vr/prometheus.yaml`, `monitoring/vr/provisioning/`, `monitoring/vr/dashboards/`.

Prometheus опрашивает `127.0.0.1:8806/metrics` каждые 5 секунд, а во время офлайн-фита `Π` — ещё и `127.0.0.1:8810/metrics`. Grafana использует этот Prometheus (`pokerlab-vr-prom`) и открывает [VR League](http://127.0.0.1:3001/d/pokerlab-vr-league) как домашнюю панель; панели `Pi · …` показывают train/validation loss, эпоху, шаг, top-1 и скорость. Оба сервиса используют сеть хоста и слушают только loopback.
