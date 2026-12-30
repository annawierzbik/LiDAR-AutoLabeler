# System automatycznej adnotacji danych LiDAR

Praca dyplomowa inżynierska — Politechnika Warszawska, Wydział Elektroniki i Technik Informacyjnych, Instytut Informatyki.

**Temat:** Projekt i implementacja systemu automatycznej adnotacji danych na potrzeby detekcji obiektów

**Autor:** Anna Wierzbik (nr albumu 331107)
**Promotor:** dr inż. Krystian Radlak

## Szybki start

```bash
python -m venv venv && venv\Scripts\activate && pip install -r requirements.txt -r requirements-dev.txt
pytest                                                # testy jednostkowe (bez GPU i bez Dockera)
python -m scripts.run_result_notebooks                # tabele i rysunki pracy z zapisanych wyników (CPU)
python -m scripts.make_thesis_figures                 # rysunki pracy: figures/thesis/
docker compose -f docker-compose.db.yml up -d         # PostgreSQL, Redis, MinIO dla testów integracyjnych
pytest -m "postgres or e2e or s3"                     # testy z bazą, przeglądarką i S3
python scripts/smoke_stack.py --up-only               # cały stos w kontenerach: https://localhost:8443
```

Detektor (OpenPCDet, GPU) i dane KITTI są potrzebne tylko do nowych detekcji: sekcje „Instalacja” i „Dane”.

## Praca dyplomowa ↔ repozytorium

Liczby w pracy pochodzą ze stanu oznaczonego tagiem **`experiments-v2.17`** (kod, wyniki, tabele i
rysunki). Każdy przebieg to jeden plik `results/<E>/<run_id>.json` z pełną konfiguracją, commitem i
środowiskiem; `results/<E>/README.md` opisuje przebiegi, a `docs/REPRODUCE.md` kolejność, czasy i
odtworzenie. Tabele (`tables/*.tex`) i rysunki (`figures/*.pdf`) robią z tych plików notebooki
(`python -m scripts.run_result_notebooks`), rysunki pracy (`figures/thesis/`) skrypt
`scripts/make_thesis_figures.py`. Skrypty eksperymentów są w `experiments/`, konfiguracje w
`experiments/configs/`.

| eksperyment | wyniki | skrypty (`experiments/`) i konfiguracje | tabele i rysunki |
|---|---|---|---|
| E0 środowisko, przecieki, podziały, metryki | `results/E0/` | `run_env_report`, `run_leakage_check`, `run_clean_train_split`, `run_make_tracking_split`, `run_eval_detector_val`, `run_model_tracking_eval`, `run_metric_crosscheck`, `run_detector_path_check`, trening `run_train_detector` (`E0_*.yaml`, `train_pointpillar_*.yaml`) | `10_detectors`, `99_results_overview` |
| E1 detekcja i śledzenie | `results/E1/` | `run_e1_detection`, `run_e1_tracking`, `run_e1_matching_check` (`E1_*.yaml`) | `10_detectors`, `20_tracking` |
| E2 ablacja trackera | `results/E2/` | `run_e2_tracker_ablation` (`E2_tracker_ablation.yaml`) | `30_effort` |
| E3 próg i siatka (wybór 0,6/3/5) | `results/E3/` | `run_e3_threshold_effort`, `run_e3_joint_grid` (`E3_*.yaml`) | `30_effort`, `figures/thesis/e3_joint_grid.pdf` |
| E4 pięć detektorów | `results/E4/` | `run_e1_detection` / `run_e1_tracking` (`E4_detection.yaml`, `E4_tracking.yaml`), `run_e4_nondeterminism`, `run_e4_threshold_sweep` | `10_detectors` |
| E5 czas przetwarzania | `results/E5/` | `run_e5_timing` (`E5_timing.yaml`) | `99_results_overview` |
| E6 detekcja na nuScenes mini | `results/E6/` | `run_convert_nuscenes`, `run_e6_nuscenes_detection` (`E6_nuscenes_detection.yaml`) | `figures/thesis/e6_*` |
| E7 śledzenie i wysiłek na nuScenes | `results/E7/` | `run_e7_nuscenes_tracking` (`E7_nuscenes_tracking.yaml`) | `figures/thesis/e7_*` |
| E8 wygładzanie śladów | `results/E8/` | `run_e8_smoothing` (`E8_smoothing.yaml`) | `figures/thesis/e8_*` |
| E9 dostrajanie na nuScenes | `results/E9/` | `run_e9_prepare`, `run_train_detector`, `run_e6_nuscenes_detection`, `run_e7_nuscenes_tracking` (`E9_*.yaml`) | `results/E9/README.md` |
| E10 podpowiedzi przeoczonych obiektów | `results/E10/` | `run_e10_hints` (`E10_hints.yaml`, `E10_frozen_test.yaml`) | `results/E10/README.md` |
| test (jednorazowy, zamrożony plan) i analizy po teście | `results/TEST/` | `run_final_test` (`frozen_test_config.yaml`), `run_posthoc_test`, `run_posthoc_gap` | `10_detectors`, `30_effort`, `99_results_overview` |
| ADR 0043 parowanie skanów z etykietami po numerze klatki | `results/ADR0043/` | `run_adr0043_compare`, `run_e8_smoothing` (`E8_smoothing_adr0043.yaml`) | `results/ADR0043/README.md` |

## Cel projektu

System wspierający przygotowanie danych treningowych dla modeli detekcji obiektów 3D, redukujący nakład pracy ręcznej poprzez automatyczne generowanie propozycji adnotacji (detekcja + tracking) i pozostawiający użytkownikowi rolę weryfikatora, a nie twórcy etykiet od zera.

Zbiór danych: **KITTI** (tracking benchmark + object detection benchmark).

## Architektura systemu

Pipeline składa się z pięciu modułów, uruchamianych sekwencyjnie dla każdej sekwencji danych:

```
Data Ingestion → Detection → Tracking & Association → Annotation Verification → Prediction Export
```

| Moduł | Katalog | Opis |
|---|---|---|
| Data Ingestion | `ingestion/` | Wczytywanie surowych chmur punktów, kalibracji i timestampów KITTI |
| Detection | `detection/` | Detekcja obiektów 3D (PointPillars, OpenPCDet), fine-tuning na KITTI |
| Tracking & Association | `tracking/` | Filtr Kalmana + metoda węgierska (tracking-by-detection) |
| Annotation Verification | `verification/`, `web/`, `api/` | Sesja weryfikacji (decyzje, edycja, cofanie, interpolacja) i interfejs w przeglądarce |
| Prediction Export | `export/` | Eksport etykiet do formatu KITTI |

## Struktura repozytorium

```
lidar-auto-annotation/
├── ingestion/          # Data Ingestion Module
├── detection/           # Detection Module (PointPillars + fine-tuning)
├── tracking/             # Tracking & Association Module (Kalman + Hungarian)
├── verification/         # Annotation Verification Module (sesja, reguły edycji, cache)
├── api/                  # API v1 (FastAPI): logowanie, sekwencje, karty, zadania, health
├── web/                  # Strony w przeglądarce (three.js) i ReviewService
├── pipeline/             # Detekcja + tracking sekwencji, budowanie sesji
├── infra/                # Magazyn sesji i plików, kolejka zadań, ustawienia (LAL_*)
├── export/               # Prediction Export Module (format KITTI)
├── configs/              # Pliki konfiguracyjne (ścieżki, hiperparametry, progi)
├── scripts/              # Skrypty uruchomieniowe i narzędzia (scripts/legacy/: archiwalne)
├── experiments/          # Eksperymenty E0–E10 i test (skrypty, konfiguracje, biblioteka)
├── study/                # Badanie z użytkownikami (przygotowane, nieprzeprowadzone)
├── deploy/               # Obrazy, nginx, Prometheus, Grafana, łatka OpenPCDet
├── tests/                # Testy jednostkowe modułów
├── data/                 # Dane KITTI (ignorowane przez git, patrz .gitignore)
├── requirements.txt
└── README.md
```

## Instalacja

```bash
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

OpenPCDet wymaga dodatkowej, osobnej instalacji (kompilacja rozszerzeń CUDA) — patrz [instrukcja OpenPCDet](https://github.com/open-mmlab/OpenPCDet/blob/master/docs/INSTALL.md). Wymagany jest GPU z obsługą CUDA do treningu/fine-tuningu; sam pipeline (bez treningu) może działać na CPU, ale znacznie wolniej.

## Uruchomienie

### Co jest potrzebne do czego

**Aplikacja WWW** (API i strony) wymaga zawsze: PostgreSQL (użytkownicy, sekwencje, karty, sesje,
zadania), Redisa (broker kolejki), co najmniej jednego workera kolejki `gpu` (otwieranie sesji z
detekcją) i jednego workera kolejki `cpu` (sesje ręczne, eksport) oraz ustawień
`LAL_SESSION_STORE=postgres`, `LAL_JOB_QUEUE=celery` i `LAL_JWT_SECRET`. Bez nich serwer nie
startuje.

**Skrypty działające tylko na plikach lokalnych** (bez bazy, Redisa i workerów):

| skrypt | co robi |
|---|---|
| `scripts.detect_frame` | detekcja na jednej klatce KITTI |
| `scripts.track_sequence` | detekcja + tracking sekwencji KITTI do pliku cache w `results/` |
| `scripts.evaluate_sequence`, `scripts.evaluate_all` | ewaluacja względem ground truth |
| `scripts.export_labels` | eksport etykiet z **pliku** sesji JSON (sesje z bazy eksportuje się w przeglądarce) |
| `scripts.verify_dataset` | sprawdzenie struktury danych KITTI |

**Skrypty wymagające PostgreSQL:** `scripts.create_user`, `scripts.legacy.import_sessions` (czyta pliki
sesji, zapisuje do bazy), `scripts.legacy.assign_session_owner`, `scripts.bench_session_store` (porównuje magazyn plikowy z bazą).
`FileSessionStore` (sesje jako pliki JSON) jest używany już tylko przez `scripts.bench_session_store`
i testy jednostkowe.

```bash
python -m scripts.track_sequence --sequence 0000   # detekcja + tracking sekwencji KITTI do pliku cache
python -m scripts.export_labels --session results/sessions/<plik>.json --folder <folder z .bin>
```

Aplikacja desktopowa (okno Open3D) została usunięta; jedynym interfejsem jest przeglądarka
(`docs/adr/0009-remove-desktop-application.md`).

### Interfejs w przeglądarce (API v1)

Serwer WWW zawsze korzysta z PostgreSQL, Redisa i workerów Celery (oba serwisy są w
`docker-compose.db.yml`). Sesja jest budowana przez workera, eksport też jest zadaniem kolejki.
Na Windows workery działają z pulą `solo`:

```bash
docker compose -f docker-compose.db.yml up -d          # PostgreSQL (port 55432) i Redis (port 56379)
export LAL_DATABASE_URL=postgresql+psycopg://lal:lal_local@127.0.0.1:55432/lal
export LAL_REDIS_URL=redis://127.0.0.1:56379/0
export LAL_SESSION_STORE=postgres LAL_JOB_QUEUE=celery
export LAL_JWT_SECRET=<losowy ciąg, co najmniej 32 znaki>
export LAL_COOKIE_SECURE=false                         # tylko lokalnie, bez TLS (http)
export LAL_DATA_ROOT=/dane/lidar                       # foldery, które admin może zarejestrować
python -m infra.migrate                                # migracje Alembic (schemat)
python -m scripts.create_user admin --role admin       # pierwszy administrator (pyta o hasło)
celery -A infra.celery_app worker -Q gpu -P solo -n gpu@%h    # otwieranie sesji z detekcją (jeden model naraz)
celery -A infra.celery_app worker -Q cpu -P solo -n cpu@%h    # eksport, sesje ręczne (można uruchomić kilka)
celery -A infra.celery_app beat                              # harmonogram: usuwanie wygasłych eksportów (jeden)
python -m scripts.web                                  # http://127.0.0.1:8000, logowanie
docker compose -f docker-compose.db.yml down           # stop (dane zostają; -v usuwa wolumen)
```

Hasło `lal_local` dotyczy tylko lokalnego kontenera (inne: zmienna `LAL_DEV_DB_PASSWORD` przy starcie;
nazwy są inne niż we wdrożeniowym `.env`, żeby ten plik nie zmieniał haseł kontenerów do testów).
Workery potrzebują tych samych zmiennych `LAL_*` co serwer.

### Wybór detektora (`docs/adr/0040-detector-selection.md`)

Modele są w rejestrze `detection/registry.yaml`: nazwa, konfiguracja, wagi, klasy, próg pewności
(`score_threshold`, 0,6) i dolna granica podpowiedzi (`hint_min_score`, 0,4), osobno dla każdego
modelu. Domyślny jest PointPillars z zoo OpenPCDet (`LAL_DEFAULT_DETECTOR`); dostępne są też
PointPillars z czystego podziału treningowego, SECOND, PV-RCNN, Voxel R-CNN (tylko samochody) i
PointPillars dostrojony na nuScenes. Tylko PointPillars ma progi dobrane na danych (E3, E10); dla
pozostałych modeli to te same wartości bez strojenia. Model bez wag (albo z innymi wagami niż w
rejestrze) jest pokazany jako niedostępny i nie blokuje aplikacji.

- Model wybiera się na stronie głównej przy otwieraniu sekwencji w trybie wspomaganym. Inny model to
  inna sesja (klucz `..._assisted_<model>`); istniejąca sesja nigdy nie jest przeliczana. Nagłówek
  strony adnotacji i lista sesji w panelu administratora pokazują model; panel ma też tabelę modeli.
- Worker GPU trzyma jeden model naraz: zadanie z innym modelem zwalnia poprzedni i ładuje nowy
  (zmiana trwa ok. 0,2-0,6 s, `results/ADR0040/`), a po `LAL_DETECTOR_IDLE_SECONDS` (600 s) bez
  zadań model jest zwalniany. Worker publikuje w Redis odciski wszystkich swoich dostępnych modeli.
- Gdy żaden worker GPU nie działa, dostępność jest nieznana: sekwencję z detekcją w cache można
  otworzyć od razu, a zadanie detekcji czeka w kolejce (strona mówi to wprost).
- `GET /api/v1/models`; `POST /api/v1/tabs` przyjmuje `model` (brak = domyślny; nieznany: 400,
  niedostępny: 409).
- Usunięte ustawienia: `LAL_WORKER_DETECTOR_CONFIG`, `LAL_WORKER_DETECTOR_CHECKPOINT`,
  `LAL_WORKER_SCORE_THRESHOLD`. Jeśli któreś jest ustawione, worker kończy się komunikatem, co je
  zastępuje.

### Podpowiedzi przeoczonych obiektów (`docs/adr/0041-missed-object-hints.md`)

W trybie wspomaganym strona adnotacji pokazuje podpowiedzi: wykrycia tego samego modelu z pewnością
między `hint_min_score` a `score_threshold` (0,4-0,6), które nie nachodzą na tory systemu (BEV IoU
≤ 0,1), w polu widzenia detektora (źródło A z E10). Podpowiedź to półprzezroczysta kolumna w kolorze
sugerowanej klasy (z przerywanym obrysem), nie pudełko; nie trafia do eksportu i nie jest decyzją
do podjęcia (ramka z samymi rozstrzygniętymi pudełkami jest przejrzana).

- `G` następna podpowiedź, `H` pokaż / ukryj. Na zaznaczonej podpowiedzi `A` / `Enter` dodaje ją jako
  pudełko (status manual, źródło „hint”; dołącza do pasującego toru tej samej klasy z pudełkiem w
  odległości ≤ 3 ramek, inaczej nowy tor), `R` / `Delete` ją odrzuca. Wszystko można cofnąć.
- Podpowiedź znika, gdy w tej ramce leży na niej dowolne pudełko sesji (także odrzucone), i wraca po
  cofnięciu tego pudełka. Nagłówek pokazuje liczniki: w ramce i w całej sekwencji.
- Sieć działa raz: zadanie detekcji uruchamia model z progiem `hint_min_score` i dzieli wykrycia
  (≥ próg systemu do trackera, reszta to kandydaci podpowiedzi). Podpowiedzi mają osobny wpis w
  cache (`<nazwa>[_f<a>-<b>]_hints.json`, per model i dolną granicę). Starsze sesje dostają je przy
  następnym otwarciu (zadanie tylko podpowiedzi na GPU, propozycje się nie zmieniają). Jeśli to się
  nie uda albo żaden worker GPU nie ma modelu, sesja otwiera się bez podpowiedzi, z komunikatem.
- `LAL_HINTS_ENABLED=false` wyłącza podpowiedzi całkowicie. `LAL_HINTS_MIN_SCORE` nie istnieje
  (dolna granica jest w rejestrze); ustawiona zatrzymuje start z komunikatem.
- Zdarzenia w logu sesji: `hint_goto`, `hint_accept` (z numerem toru i `joined`), `hint_dismiss`,
  `hints_toggle`, `hints_unavailable`.

### Badanie z użytkownikami (`study/`, `docs/adr/0042-user-study.md`)

**Status: przygotowane, nieprzeprowadzone (badanie odwołane 2026-12-21).** Skrypty, stos
(`study/docker-compose.study.yml`), scenariusz, testy i instrukcja uruchomienia są w
[`study/README.md`](study/README.md).

- Logowanie: role `annotator` i `admin`; hasła jako skróty argon2. Tokeny JWT są wyłącznie w
  ciasteczkach HttpOnly, żądania zmieniające stan niosą nagłówek CSRF
  (`docs/adr/0016-auth-tokens-and-csrf.md`). Kolejnych użytkowników dodaje admin w panelu
  `/admin`, w API (`POST /api/v1/users`) lub `scripts.create_user`.
- Sekwencje: użytkownik wgrywa archiwum `.zip` z plikami `.bin` (limit rozmiaru, bezpieczne
  rozpakowanie), admin rejestruje folder leżący pod `LAL_DATA_ROOT` dla wybranego użytkownika
  (`docs/adr/0003-sequence-sources.md`). Wpisywanie dowolnej ścieżki zostało usunięte.
  Wgraną sekwencję usuwa jej właściciel lub admin (`DELETE /api/v1/sequences/<id>`); gdy ma
  sesje, tylko admin z `force=true` (sesje też są usuwane). Usuwane są klatki i wpisy cache detekcji.
- Każdy użytkownik widzi tylko swoje sekwencje, sesje i zadania; admin widzi wszystko
  (`docs/adr/0017-ownership-tabs-and-session-locks.md`).
- Dokumentacja API (Swagger UI): `/api/v1/docs` przy lokalnym `scripts.web`; we wdrożeniu tylko na
  hoście ops `swagger.localhost` (sekcja „Operations tools”); stan: `/healthz` i `/readyz`
  (`docs/adr/0018-api-v1-conventions.md`). Serwer nie trzyma stanu między żądaniami, więc kilka
  procesów API może działać za load balancerem.

Sesje zapisane wcześniej w plikach można przenieść do bazy:
`python -m scripts.legacy.import_sessions --owner <użytkownik>` (plik `..._assisted.json` trafia pod klucz
`..._assisted_<model>`: model sesji lub model z jej zapisu detektora, inaczej `unknown`;
`docs/adr/0040-detector-selection.md`). Sesje bez właściciela, które już są w
bazie (widzi je tylko admin), przypisuje `python -m scripts.legacy.assign_session_owner <użytkownik> --all`
(`--list` pokazuje je, `--dry-run` tylko wypisuje nowe klucze). Potem otwiera je karta tego
użytkownika dla tej samej sekwencji (`docs/adr/0017-ownership-tabs-and-session-locks.md`).

### Testy

```bash
pytest                                  # testy jednostkowe
pytest tests/test_experiments           # testy eksperymentów
pytest -m postgres                      # testy z bazą, w tym API v1 (wymaga docker-compose.db.yml)
pytest -m e2e                           # testy w przeglądarce: API, worker, baza, Redis (requirements-dev.txt, Chromium)
pytest -m worker                        # prawdziwe procesy workerów Celery (Redis + PostgreSQL)
pytest -m gpu                           # testy z prawdziwym modelem (GPU, OpenPCDet, dane KITTI)
pytest -m s3                            # S3BlobStore na MinIO i SeaweedFS, API na MinIO (patrz niżej)
python scripts/smoke_stack.py           # cały stos z docker-compose.yml przez nginx (patrz niżej)
```

Testy `-m s3` potrzebują MinIO i SeaweedFS:
`docker compose -f docker-compose.db.yml -f tests/s3compat/docker-compose.s3compat.yml up -d`.

## Wdrożenie w kontenerach (docker compose)

Pełny stos z `docker-compose.yml`: nginx (TLS, jedyny opublikowany port), API (skalowalne),
worker-cpu (skalowalny), worker-gpu (profil `gpu`), scheduler (zadania okresowe), PostgreSQL,
Redis, MinIO i jednorazowa migracja. API i workery nie dzielą systemu plików: klatki, cache detekcji
i eksporty są w MinIO, stan w PostgreSQL, kolejka w Redisie
(`docs/adr/0019-containers-and-gateway.md`, `docs/adr/0020-object-storage-and-uploads-by-prefix.md`).

### Start i stop

```bash
cp .env.example .env                 # uzupełnij wszystkie sekrety; bez nich compose nie wystartuje
python scripts/make_dev_cert.py      # tylko dla https://localhost (certyfikat samopodpisany);
                                     # prawdziwy certyfikat: tls.crt i tls.key w folderze LAL_TLS_DIR
docker compose up -d --build                     # bez GPU (cpu-only): tylko tryb ręczny
docker compose --profile gpu up -d --build       # z workerem GPU; w .env LAL_ASSISTED_MODE=true
docker compose ps                                # stan i healthchecki
docker compose down                              # stop; dane zostają w wolumenach
docker compose down -v                           # stop i USUNIĘCIE danych (baza, MinIO)
```

Worker GPU wymaga sterownika NVIDIA i NVIDIA Container Toolkit; wagi (`pointpillar_7728.pth` oraz
`model_zoo/second.pth`, `model_zoo/pv_rcnn.pth`, `model_zoo/voxel_rcnn_car.pth`) są montowane z
folderu `LAL_MODELS_DIR` (domyślnie `./checkpoints`), nie ma ich w obrazie. Modele spoza
`checkpoints/` (PointPillars z czystego podziału i dostrojony na nuScenes) są w obrazie niedostępne,
dopóki nie dostarczy się ich konfiguracji i wag.
Na `https://localhost` ustaw `LAL_HSTS_MAX_AGE=0`, inaczej przeglądarka zapamięta HTTPS dla
wszystkich portów localhost.

### Pierwszy administrator

```bash
docker compose exec api python -m scripts.create_user admin --role admin    # pyta o hasło dwa razy
```

Kolejnych użytkowników dodaje admin w panelu administratora albo tym samym poleceniem.

### Panel administratora (`/admin`)

Admin widzi na stronie głównej link „Admin”. Inni użytkownicy go nie widzą, a API i tak odmawia
im danych administracyjnych (`docs/adr/0026-admin-panel.md`).

| zadanie | w przeglądarce (`/admin`) | tylko CLI / API |
|---|---|---|
| lista użytkowników, nowy użytkownik (nazwa, hasło, rola) | tak | `scripts.create_user`, `POST /api/v1/users` |
| pierwszy administrator | — | `scripts.create_user … --role admin` |
| zmiana roli, hasła, usunięcie użytkownika | — | brak endpointu (baza danych) |
| lista wszystkich sekwencji, usunięcie wgranej (także razem z sesjami) | tak | `DELETE /api/v1/sequences/<id>[?force=true]` |
| rejestracja folderu z serwera | na stronie głównej | `POST /api/v1/sequences/register` |
| zadania wszystkich użytkowników, anulowanie | tak | `POST /api/v1/jobs/<id>/cancel` |
| sesje wszystkich użytkowników (podgląd) | tak | `GET /api/v1/sessions` |
| przypisanie starych sesji do użytkownika | — | `scripts.legacy.assign_session_owner` |

### Skalowanie

```bash
docker compose up -d --scale api=2 --scale worker-cpu=3
```

nginx rozkłada żądania na wszystkie repliki API (także dodane później). Worker GPU i scheduler
działają w jednej kopii. Każde późniejsze `docker compose up -d` bez `--scale` wraca do jednej
repliki, więc podawaj te same `--scale` przy każdym `up`.

### Kopia zapasowa i odtworzenie

PostgreSQL (użytkownicy, sekwencje, sesje, zadania):

```bash
mkdir -p backup
docker compose exec -T postgres pg_dump -U lal -Fc lal > backup/lal.dump
# odtworzenie (aplikacja zatrzymana, baza działa):
docker compose stop api worker-cpu scheduler worker-gpu
docker compose exec -T postgres pg_restore -U lal -d lal --clean --if-exists < backup/lal.dump
docker compose start api worker-cpu scheduler      # (i worker-gpu z --profile gpu)
```

MinIO (klatki wgranych sekwencji, cache detekcji, eksporty) jako archiwum wolumenu, przy
zatrzymanym MinIO (`<projekt>` to nazwa projektu compose, domyślnie `lidar-autolabeler`). W Git
Bash na Windows ustaw najpierw `export MSYS_NO_PATHCONV=1`, inaczej ścieżka `/backup/...` w
kontenerze zostanie zamieniona na ścieżkę Windows:

```bash
docker compose stop minio
docker run --rm -v <projekt>_miniodata:/data:ro -v "$PWD/backup:/backup" alpine:3.22.2     tar czf /backup/minio.tgz -C /data .
docker compose start minio
# odtworzenie:
docker compose stop minio
docker run --rm -v <projekt>_miniodata:/data -v "$PWD/backup:/backup" alpine:3.22.2     sh -c "find /data -mindepth 1 -delete && tar xzf /backup/minio.tgz -C /data"
docker compose start minio
```

Obie kopie rób razem: sesje w bazie odwołują się do wgranych klatek i cache w MinIO.

### Aktualizacja (z migracjami)

```bash
git pull
docker compose build                       # nowe obrazy
docker compose run --rm migrate            # migracje bazy (Alembic) i bucket, zanim ruszy nowy kod
docker compose up -d                       # restart usług na nowych obrazach
```

Przed aktualizacją zrób kopię zapasową. Migracje idą tylko do przodu; powrót do starszej wersji
to odtworzenie kopii.

### Operations tools

Narzędzia operatora są domyślnie wyłączone i działają tylko z drugim plikiem compose:

```bash
# w .env: LAL_OPS_PASSWORD, LAL_PGADMIN_EMAIL, LAL_PGADMIN_PASSWORD, LAL_GRAFANA_PASSWORD (bez nich odmowa startu)
python scripts/make_dev_cert.py           # certyfikat z nazwami db., s3., metrics., swagger.localhost
docker compose -f docker-compose.yml -f docker-compose.ops.yml --profile ops up -d
```

| adres (ten sam port HTTPS co aplikacja) | narzędzie | własne logowanie |
|---|---|---|
| `https://db.localhost` | pgAdmin, serwer „lal” skonfigurowany | `LAL_PGADMIN_EMAIL` / `LAL_PGADMIN_PASSWORD`; hasło bazy (`LAL_DB_PASSWORD`) przy połączeniu |
| `https://s3.localhost` | konsola MinIO | `LAL_MINIO_USER` / `LAL_MINIO_PASSWORD` |
| `https://metrics.localhost` | Grafana z Prometheusem i dashboardem „LiDAR AutoLabeler” | `LAL_GRAFANA_USER` / `LAL_GRAFANA_PASSWORD` |
| `https://swagger.localhost/api/v1/docs` | dokumentacja API (Swagger UI) | logowanie aplikacji |

Przed każdym z tych adresów brama pyta o login i hasło HTTP (`LAL_OPS_USER` / `LAL_OPS_PASSWORD`) i
wpuszcza tylko adresy z `LAL_OPS_ALLOW` (domyślnie 127.0.0.1 i host Dockera). Bez warstwy ops te
adresy odpowiadają 404. Żadne narzędzie, ani PostgreSQL, Redis i API MinIO, nie publikuje portu.
Przeglądarki kierują `*.localhost` na 127.0.0.1 same. Na porcie innym niż 443 dopisz go do adresu
(np. `https://db.localhost:8443`).

**Swagger UI:** najpierw `POST /api/v1/auth/login` → „Try it out” (nazwa i hasło użytkownika
aplikacji). Ciasteczka logowania działają potem dla każdego wywołania ze strony, a strona sama dodaje
nagłówek `X-CSRF-Token` (z ciasteczka `lal_csrf`) i `X-Client-Id`. Bez tego nagłówka API odrzuca
zmiany (403). Ukrycie dokumentacji ogranicza ekspozycję, ale nie jest kontrolą dostępu: każdy
endpoint sam sprawdza logowanie, rolę i właściciela.

W prawdziwym wdrożeniu zamiast hasła bramy byłby VPN albo SSO przed narzędziami
(`docs/adr/0027-ops-layer.md`).

### Logi i metryki

Każdy proces loguje na stdout jeden obiekt JSON na linię (`LAL_LOG_FORMAT=json`, albo `text` do
czytania w konsoli) z `request_id` i `job_id`. Ten sam identyfikator żądania pojawia się w logach
nginx, API i workera, który wykonał zadanie z tego żądania:

```bash
docker compose logs api worker-cpu nginx | grep <request_id>     # z nagłówka X-Request-ID odpowiedzi
docker compose --profile monitoring up -d                         # Prometheus (bez publicznego portu)
docker compose exec prometheus wget -qO- localhost:9090/api/v1/targets
```

Metryki: opóźnienie żądań API, długość kolejek (z tabeli zadań), czas trwania zadań i liczba
zadań GPU (`docs/adr/0023-structured-logs-and-metrics.md`). `/metrics` nie jest dostępne przez
nginx.

### Testy obciążenia

```bash
python scripts/load_test.py queue --workers 1,2,4 --jobs 40          # przepustowość kolejki cpu (docker-compose.db.yml)
python scripts/smoke_stack.py --up-only --env LAL_LOGIN_RATE=600r/m  # stos do testu przez nginx
python scripts/load_test.py annotators --url https://localhost:8443 --admin-password <hasło> --users 10 --insecure
```

Surowe wyniki trafiają do CSV; metoda i wyniki z 2026-11-17: `docs/adr/0025-load-tests.md`.

### Test dymny całego stosu

```bash
python scripts/smoke_stack.py              # stawia stos z losowymi sekretami, testuje przez nginx, sprząta
python scripts/smoke_stack.py --ops        # to samo z warstwą ops (pgAdmin, Grafana, hosty ops)
```

Skrypt tworzy admina, uruchamia scenariusz w przeglądarce na `https://localhost:8443` (dwóch
użytkowników, wgranie, tryb assisted z fałszywym detektorem, przegląd, cofanie, eksport,
zakończenie), skaluje worker-cpu do 3, sprawdza limit logowań i usuwa stos (`down -v`).
`--gpu` używa prawdziwego workera GPU zamiast fałszywego detektora.
`--study` stawia stos badania (`study/docker-compose.study.yml`, prawdziwy worker GPU z `pointpillars_clean`),
zapisuje fragmenty z KITTI i sprawdza `setup_user_study setup` oraz `dump` w kontenerze API.

## Dane

Pobierz zbiór KITTI (tracking benchmark) ze strony [cvlibs.net/datasets/kitti](https://www.cvlibs.net/datasets/kitti/) i umieść w `data/raw/` zgodnie ze strukturą opisaną w `data/raw/README.md`.

## Status projektu

Projekt w fazie realizacji (październik 2026 – styczeń 2027). Szczegółowy harmonogram i podział na zadania — zobacz tablicę Jira (projekt PI).

## Powiązane dokumenty

- Architektura docelowa (komponenty i przepływy żądań, diagramy Mermaid): `docs/architecture/target_state.md`.
- Decyzje projektowe: `docs/adr/`.

- Praca dyplomowa (rozdziały teoretyczne): patrz katalog dokumentacji pracy (poza repozytorium kodu).
