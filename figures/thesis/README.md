# Wykresy do pracy (wersje polskie)

Generuje je wyłącznie `python -m scripts.make_thesis_figures` z plików wyników w `results/` (CPU, bez GPU,
bez cache detekcji); ten plik też. Oryginalne wykresy notebooków w `figures/` nie są zmieniane.
Wspólny styl: PDF wektorowy, jedna czcionka (DejaVu Sans, osadzona, także w indeksach), przecinek dziesiętny,
szerokość 15 cm (kolumna tekstu A4). Kolor należy do modelu / modelu wysiłku / wariantu i jest stały we
wszystkich wykresach; linie różnią się też znacznikiem (czytelne w druku w skali szarości).

## `e0_leakage_vs_seed_car.pdf` – Przeciek danych a rozrzut seedów (samochody)

Różnica AP40 samochodów między PointPillars trenowanym na pełnym `train` i na `train_clean` (seed 666), obok różnicy dwóch seedów modelu clean (1 − 666), na 14 sekwencjach trackingu, których przejazdy są w pełnym `train`, na 7 czystych sekwencjach i na KITTI val (AP R40 3D, poziom średni, `tools/test.py`). Na sekwencjach trackingu: metryka repozytorium (AP40 bez filtra trudności, crop kamery). Odpowiednik `figures/e0_leakage_vs_seed_car.pdf` (notebook `99_results_overview`).

Pliki wyników:
* `results/E0/20261029-021254_val_clean_666_1b274f.json`
* `results/E0/20261029-021601_val_full_666_7136c1.json`
* `results/E0/20261205-143257_tracking_full_666_78db33.json`
* `results/E0/20261205-143423_tracking_clean_666_61dde3.json`
* `results/E0/20261205-153652_tracking_full_666_58b787.json`
* `results/E0/20261205-153837_tracking_clean_666_4a0b80.json`
* `results/E0/20261206-050422_val_clean_1_c3236b.json`
* `results/E0/20261206-050720_tracking_clean_1_28ae45.json`
* `results/E0/20261206-050922_tracking_clean_1_4ef157.json`

## `e1_car_ap40_distance.pdf` – AP samochodów wg odległości na KITTI val (E1)

AP40 3D i BEV samochodów w przedziałach odległości od LiDAR-u (0–20, 20–40, > 40 m), PointPillars clean, seed 666 i seed 1, wrapper detektora systemu z cropem kamery, metryka repozytorium. Odpowiednik `figures/e1_car_ap40_distance.pdf` (notebook `10_detectors`).

Pliki wyników:
* `results/E1/20261205-160657_detection_val_clean_666_d23a49.json`
* `results/E1/20261206-051327_detection_val_clean_1_77d6e6.json`

## `e1_dev_mota_per_sequence.pdf` – MOTA na sekwencjach dev (E1)

MOTA na każdej z 11 sekwencji dev (podział v2), detektor PointPillars clean (słupki: seed 666, punkty: seed 1), próg 0,5, tracker z parametrami sprzed ADR 0037 (max_age 3). Odpowiednik `figures/e1_dev_mota_per_sequence.pdf` (notebook `20_tracking`).

Pliki wyników:
* `results/E1/20261205-160436_tracking_clean_666_3115f2.json`
* `results/E1/20261206-051141_tracking_clean_1_0cd3de.json`

## `e3_threshold_effort_models.pdf` – Próg pewności a wysiłek i MOTA (E3)

Stosunek wysiłku według modeli v1, v2, v2.1 i MOTA w funkcji progu pewności detekcji (dev, tracker domyślny 0,5 / min_hits 3 / max_age 3); kółko = minimum. Próg 0,1 pominięty (MOTA −57,7 %, poza skalą). Odpowiednik `figures/e3_threshold_effort_models.pdf` (notebook `30_effort`).

Pliki wyników:
* `results/E3/20261206-124644_e3_thr0.1_996a67.json`
* `results/E3/20261206-124853_e3_thr0.2_d13e7e.json`
* `results/E3/20261206-125021_e3_thr0.3_930007.json`
* `results/E3/20261206-125121_e3_thr0.4_2132d0.json`
* `results/E3/20261206-125216_e3_thr0.5_e1c7f9.json`
* `results/E3/20261206-125326_e3_thr0.6_3a0fd0.json`
* `results/E3/20261206-125415_e3_thr0.7_608457.json`
* `results/E3/20261206-125516_e3_thr0.8_776089.json`
* `results/E3/20261206-125608_e3_thr0.9_6367ca.json`

## `e3_effort_vs_tau_fix.pdf` – Wysiłek a próg poprawki τ_fix (E3)

Konfiguracja c (próg 0,5, min_hits 3, max_age 3) na dev: liczba operacji ręcznie i z systemem (v2, v2.1) oraz ich stosunek w funkcji przesunięcia τ_fix wszystkich klas naraz (domyślnie Car 0,7, Pedestrian i Cyclist 0,5). Odpowiednik `figures/e3_effort_vs_tau_fix.pdf` (notebook `30_effort`).

Pliki wyników:
* `results/E3/20261206-135205_e3_joint_grid_selection_f47803.json`

## `e3_joint_grid.pdf` – Wspólna siatka próg × min_hits × max_age (E3)

24 konfiguracje na dev: stosunek wysiłku v2.1 a MOTA, kolor i znacznik = próg pewności; szare pole = tolerancja 2 % od minimum v2.1 z reguły wyboru (ADR 0034); obwiedziona = konfiguracja wybrana. Odpowiednik `figures/e3_joint_grid.pdf` (notebook `30_effort`).

Pliki wyników:
* `results/E3/20261206-135205_e3_joint_grid_selection_f47803.json`

## `e4_threshold_sweep.pdf` – Przegląd progów pewności dla pięciu detektorów (E4)

MOTA i stosunek wysiłku v2.1 (wszystkie klasy i tylko Car) w funkcji progu pewności na 7 czystych sekwencjach trackingu, tracker domyślny; kółko = najlepszy punkt krzywej (wyrocznia wybrana na danych ewaluacyjnych, z sekwencją 0019 z podziału testowego; opisowo, nieużywane do wyboru). Odpowiednik `figures/e4_threshold_sweep.pdf` (notebook `10_detectors`).

Pliki wyników:
* `results/E4/20261206-135335_threshold_sweep_clean_666_ef155c.json`
* `results/E4/20261206-140622_threshold_sweep_zoo_402086.json`
* `results/E4/20261206-141704_threshold_sweep_second_e82b61.json`
* `results/E4/20261206-142846_threshold_sweep_pv_rcnn_c9ec10.json`
* `results/E4/20261206-143904_threshold_sweep_voxel_rcnn_car_7127e9.json`

## `e5_warm_steps.pdf` – Czas kroków potoku na klatkę (E5)

Mediana czasu na klatkę w ciepłym procesie (dev, PointPillars clean, RTX 4070) dla kroków odczyt, detekcja, śledzenie, eksport; wąsy = kwartyle Q1–Q3. Odpowiednik `figures/e5_warm_steps.pdf` (notebook `99_results_overview`).

Pliki wyników:
* `results/E5/20261205-162355_timing_clean_666_aea19d.json`

## `test_effort_vs_tau_fix.pdf` – Wysiłek a τ_fix na teście i dev (konfiguracja a)

Jedyny przebieg na podziale testowym (plan zamrożony, experiments-v2.10), konfiguracja a (0,6/3/5): stosunek wysiłku v2 i v2.1 oraz koszt względny (ręcznie i z systemem v2.1, względem kosztu ręcznego przy przesunięciu 0) w funkcji przesunięcia τ_fix; linia ciągła = test, przerywana = dev. Odpowiednik `figures/test_effort_vs_tau_fix.pdf` (notebook `30_effort`).

Pliki wyników:
* `results/TEST/20261206-145141_final_test_d6bcdd.json`

## `posthoc_test_a_vs_c.pdf` – Analiza post hoc: konfiguracje a i c na sekwencjach testu

Analiza post hoc (niezarejestrowana wcześniej, nieużywana do żadnego wyboru): różnica wysiłku v2.1 (c − a) i MOTA (a − c) na każdej z 10 sekwencji testu; niebieski = lepsza a, pomarańczowy = lepsza c. Odpowiednik `figures/posthoc_test_a_vs_c.pdf` (notebook `99_results_overview`).

Pliki wyników:
* `results/TEST/20261206-160807_posthoc_analysis_7067e8.json`

## `e6_car_bev_ap40_distance.pdf` – AP BEV samochodów wg odległości na nuScenes mini (E6)

AP40 BEV samochodów w przedziałach odległości od LiDAR-u dla wszystkich sześciu detektorów trenowanych na KITTI, bez strojenia, na klatkach kluczowych nuScenes v1.0-mini: punkty `aligned`, klin przedni ±39,75°, metryka repozytorium (IoU 0,7). Pod przedziałem liczba obiektów GT (ta sama dla wszystkich modeli). Nowy wykres.

Pliki wyników:
* `results/E6/20261207-215220_e6_nuscenes_detection_f7b34c.json`
* `results/E6/20261207-215251_e6_nuscenes_detection_70e813.json`
* `results/E6/20261207-215435_e6_nuscenes_detection_d51ec0.json`
* `results/E6/20261207-215636_e6_nuscenes_detection_66a6ce.json`
* `results/E6/20261207-215956_e6_nuscenes_detection_16eb24.json`
* `results/E6/20261207-220734_e6_nuscenes_detection_94417e.json`

## `e7_car_distance_effort_mota.pdf` – Wysiłek v2.1 i MOTA samochodów wg odległości na nuScenes mini (E7)

Stosunek wysiłku v2.1 i MOTA dla samochodów w przedziałach odległości (0–20, 20–40, > 40 m) na nuScenes v1.0-mini (klin przedni, `aligned`), PointPillars clean (seed 666), SECOND i PV-RCNN, konfiguracje a (0,6/3/5, linia ciągła) i c (0,5/3/3, przerywana). Śledzenie na wszystkich klatkach 10 Hz, CLEAR MOT i wysiłek na klatkach kluczowych 2 Hz: wysiłek nie jest wprost porównywalny z KITTI (ADR 0035). Opisowo, bez wyboru. Nowy wykres.

Pliki wyników:
* `results/E7/20261208-230846_e7_nuscenes_tracking_3d1580.json`

## `e8_effort_vs_tau_fix_smoothing.pdf` – Wysiłek v2.1 a τ_fix dla wariantów wygładzania (E8)

KITTI dev, detekcje clean_666 z cache E1, konfiguracje a i c: stosunek wysiłku v2.1 przy przesunięciu τ_fix −0,1 / 0 / +0,1 dla czterech wariantów wygładzania śladów (etap 1, ADR 0036); dolny rząd: zmiana względem wariantu bez wygładzania; kropkowana linia = próg −2 % reguły wyboru (dotyczy tylko konfiguracji a). Żaden wariant nie spełnia reguły; E8 zamknięty po etapie 1. Nowy wykres.

Pliki wyników:
* `results/E8/20261209-194121_e8_smoothing_stage1_65ff48.json`
