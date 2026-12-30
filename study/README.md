# Badanie z użytkownikami (ADR 0042)

**Status: przygotowane, nieprzeprowadzone** (badanie odwołane 2026-12-21; decyzja z 2026-12-29).
Skrypty, stos, scenariusz i testy są gotowe i sprawdzone próbą generalną (test e2e), ale żadna sesja z
uczestnikami się nie odbyła, a tag `study-v1` nie powstał. Decyzje i ich uzasadnienie:
[`docs/adr/0042-user-study.md`](../docs/adr/0042-user-study.md).

Pięciu uczestników (U1–U5), tryb ręczny i wspomagany (`pointpillars_clean`, próg 0,6, podpowiedzi) na
fragmentach KITTI z GT: S (szkolenie, 0010:165–184), F1 (0002:65–84), F2 (0014:55–76).

## Zawartość

| plik | co to jest |
|---|---|
| `select_study_fragments.py` | wybór fragmentów S, F1, F2 z detekcji modelu badania → `docs/fragments.json` |
| `setup_user_study.py` | foldery fragmentów z KITTI, konta U1–U5, rejestracje sekwencji, precompute, reset uczestnika |
| `analyze_user_study.py` | zrzut danych badania z bazy (JSON) i analiza: tabele `tables/user_study*`, wykres `figures/user_study/` |
| `docker-compose.study.yml` | nakładka na `docker-compose.yml`: model badania, tryb wspomagany, wagi `pointpillars_clean` tylko do odczytu |
| `docs/` | `protocol.md` (scenariusz i dziennik), `fragments.json`, `assignments.csv` (rotacja), `sus_template.csv` |
| `tests/` | testy jednostkowe (miary, wybór, setup) i próba generalna jednego uczestnika w przeglądarce (`test_rehearsal.py`, marker `e2e`) |

## Jak uruchomić

Z katalogu głównego repozytorium (moduły uruchamia się jako `study.*`):

```bash
python -m study.select_study_fragments --detections results/ADR0042/detections   # wybór fragmentów (już zapisany)
python -m study.setup_user_study fragments --data-dir <katalog danych badania>   # foldery fragmentów z KITTI
export LAL_DATA_DIR=<katalog danych badania> LAL_HTTPS_PORT=<wolny port> LAL_HTTP_PORT=<wolny port>
docker compose -p lal-study -f docker-compose.yml -f study/docker-compose.study.yml --profile gpu up -d --build
docker compose -p lal-study -f docker-compose.yml -f study/docker-compose.study.yml run --rm api \
    python -m study.setup_user_study setup          # konta U1–U5 (hasła raz na ekranie), rejestracje, precompute
python -m study.setup_user_study reset U3           # usuwa sesje uczestnika, zostawia konto i cache
docker compose -p lal-study -f docker-compose.yml -f study/docker-compose.study.yml run --rm -T api \
    python -m study.analyze_user_study dump --out - > <poza repozytorium>/user_study_dump.json
python -m study.analyze_user_study analyze --dump <poza repozytorium>/user_study_dump.json --sus study/docs/sus.csv
```

Przebieg sesji, dziennik moderatora i postępowanie przy przerwanej sesji: `docs/protocol.md`.

## Testy

```bash
pytest study                                         # testy jednostkowe
docker compose -f docker-compose.db.yml up -d
pytest -m e2e study/tests/test_rehearsal.py          # próba generalna (PostgreSQL, Redis, Chromium)
python scripts/smoke_stack.py --study                # stos badania z prawdziwym workerem GPU
```
