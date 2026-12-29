# Wykresy do pracy (wersje polskie)

Generuje je wyłącznie `python -m scripts.make_thesis_figures` z plików wyników w `results/` (CPU, bez GPU,
bez cache detekcji); ten plik też. Oryginalne wykresy notebooków w `figures/` nie są zmieniane.
Wspólny styl: PDF wektorowy, jedna czcionka (DejaVu Sans, osadzona, także w indeksach), przecinek dziesiętny,
szerokość 15 cm (kolumna tekstu A4). Kolor należy do modelu / modelu wysiłku / wariantu i jest stały we
wszystkich wykresach; linie różnią się też znacznikiem (czytelne w druku w skali szarości).

## `e0_leakage_vs_seed_car.pdf` – Przeciek danych a rozrzut ziaren losowania (samochody)

Różnica AP40 samochodów między PointPillars trenowanym na pełnym zbiorze treningowym i na czystym (bez przejazdów z sekwencji śledzenia; ziarno 666), obok różnicy dwóch ziaren modelu czystego (1 − 666), na 14 sekwencjach śledzenia, których przejazdy są w pełnym zbiorze treningowym, na 7 czystych sekwencjach i na KITTI val (AP R40 3D, poziom średni, oficjalny skrypt ewaluacji OpenPCDet). Na sekwencjach śledzenia: metryka repozytorium (AP40 bez filtra trudności, przycięcie do pola widzenia kamery). Odpowiednik `figures/e0_leakage_vs_seed_car.pdf` (notebook `99_results_overview`).

Pliki wyników:
* `results/E0/20261029-021254_val_clean_666_1b274f.json`
* `results/E0/20261029-021601_val_full_666_7136c1.json`
* `results/E0/20261205-143257_tracking_full_666_78db33.json`
* `results/E0/20261205-143423_tracking_clean_666_61dde3.json`
* `results/E0/20261206-050422_val_clean_1_c3236b.json`
* `results/E0/20261206-050720_tracking_clean_1_28ae45.json`
* `results/E0/20261228-175015_tracking_clean_666_2c8d2e.json`
* `results/E0/20261228-175041_tracking_full_666_b0c1a7.json`
* `results/E0/20261228-175105_tracking_clean_1_d40617.json`

## `e1_car_ap40_distance.pdf` – AP samochodów wg odległości na KITTI val (E1)

AP40 3D i BEV samochodów w przedziałach odległości od LiDAR-u (0–20, 20–40, > 40 m), PointPillars czysty, ziarno 666 i ziarno 1, moduł detekcji systemu z przycięciem do pola widzenia kamery, metryka repozytorium. Odpowiednik `figures/e1_car_ap40_distance.pdf` (notebook `10_detectors`).

Pliki wyników:
* `results/E1/20261205-160657_detection_val_clean_666_d23a49.json`
* `results/E1/20261206-051327_detection_val_clean_1_77d6e6.json`

## `e1_dev_mota_per_sequence.pdf` – MOTA na sekwencjach dev (E1)

MOTA na każdej z 11 sekwencji dev, detektor PointPillars czysty (słupki: ziarno 666, punkty: ziarno 1), próg 0,5, tracker z pierwotnymi parametrami (max_age 3). Odpowiednik `figures/e1_dev_mota_per_sequence.pdf` (notebook `20_tracking`).

Pliki wyników:
* `results/E1/20261228-175133_tracking_clean_666_a38636.json`
* `results/E1/20261228-175202_tracking_clean_1_1356fb.json`

## `e3_threshold_effort_models.pdf` – Próg pewności a wysiłek i MOTA (E3)

Stosunek wysiłku według modeli v1, v2, v2.1 i MOTA w funkcji progu pewności detekcji (dev, tracker wyjściowy 0,5/3/3); kółko = minimum. Próg 0,1 pominięty (MOTA −50,0 %, poza skalą). Odpowiednik `figures/e3_threshold_effort_models.pdf` (notebook `30_effort`).

Pliki wyników:
* `results/E3/20261228-181236_e3_thr0.1_b90e8b.json`
* `results/E3/20261228-181505_e3_thr0.2_45d3c9.json`
* `results/E3/20261228-181643_e3_thr0.3_cdf332.json`
* `results/E3/20261228-181751_e3_thr0.4_2f0e58.json`
* `results/E3/20261228-181854_e3_thr0.5_86afc5.json`
* `results/E3/20261228-182015_e3_thr0.6_3a40e8.json`
* `results/E3/20261228-182112_e3_thr0.7_120532.json`
* `results/E3/20261228-182224_e3_thr0.8_df022b.json`
* `results/E3/20261228-182326_e3_thr0.9_2d57ca.json`

## `e3_effort_vs_tau_fix.pdf` – Wysiłek a próg poprawki τ_fix (E3)

Konfiguracja c (0,5/3/3: próg, min_hits, max_age) na dev: liczba operacji ręcznie i z systemem (v2, v2.1) oraz ich stosunek w funkcji przesunięcia τ_fix wszystkich klas naraz (wartości wyjściowe: Car 0,7, Pedestrian i Cyclist 0,5). Odpowiednik `figures/e3_effort_vs_tau_fix.pdf` (notebook `30_effort`).

Pliki wyników:
* `results/E3/20261228-192725_e3_joint_grid_selection_4debfa.json`

## `e3_joint_grid.pdf` – Wspólna siatka próg × min_hits × max_age (E3)

24 konfiguracje na dev: stosunek wysiłku v2.1 a MOTA, kolor i znacznik = próg pewności; szare pole = tolerancja 2 % od minimum v2.1 z reguły wyboru; obwiedziona i podpisana = konfiguracja wybrana 0,6/3/5. Zakresy osi z danych, widoczne wszystkie 24 punkty. Odpowiednik `figures/e3_joint_grid.pdf` (notebook `30_effort`).

Pliki wyników:
* `results/E3/20261228-192725_e3_joint_grid_selection_4debfa.json`

## `e4_threshold_sweep.pdf` – Przegląd progów pewności dla pięciu detektorów (E4)

MOTA i stosunek wysiłku v2.1 (wszystkie klasy i tylko Car) w funkcji progu pewności na 7 czystych sekwencjach śledzenia, tracker wyjściowy; kółko = najlepszy punkt krzywej (wyrocznia wybrana na danych ewaluacyjnych, z sekwencją 0019 z podziału testowego; opisowo, nieużywane do wyboru). Odpowiednik `figures/e4_threshold_sweep.pdf` (notebook `10_detectors`).

Pliki wyników:
* `results/E4/20261228-193047_threshold_sweep_clean_666_ec925a.json`
* `results/E4/20261228-194507_threshold_sweep_zoo_6d0793.json`
* `results/E4/20261228-195712_threshold_sweep_second_cc8f0e.json`
* `results/E4/20261228-201048_threshold_sweep_pv_rcnn_cee517.json`
* `results/E4/20261228-202226_threshold_sweep_voxel_rcnn_car_2bd351.json`

## `e5_warm_steps.pdf` – Czas kroków potoku na klatkę (E5)

Mediana czasu na klatkę w ciepłym procesie (dev, PointPillars czysty, RTX 4070) dla kroków odczyt, detekcja, śledzenie, eksport; wąsy = kwartyle Q1–Q3. Odpowiednik `figures/e5_warm_steps.pdf` (notebook `99_results_overview`).

Pliki wyników:
* `results/E5/20261205-162355_timing_clean_666_aea19d.json`

## `test_effort_vs_tau_fix.pdf` – Wysiłek a τ_fix na teście i dev (konfiguracja a)

Jedyny przebieg na podziale testowym (plan zamrożony przed testem), konfiguracja a (0,6/3/5): stosunek wysiłku v2 i v2.1 oraz koszt względny (ręcznie i z systemem v2.1, względem kosztu ręcznego przy przesunięciu 0) w funkcji przesunięcia τ_fix; linia ciągła = test (bez zmian), przerywana = dev. Dev: przeliczony przebieg siatki E3 po poprawce parowania skanów z etykietami (0,6/3/5, PointPillars czysty, ziarno 666; punkt przy przesunięciu 0 równy przebiegowi siatki tej konfiguracji), nie część dev przebiegu testowego. Odpowiednik `figures/test_effort_vs_tau_fix.pdf` (notebook `30_effort`, tam dev nadal z przebiegu testowego).

Pliki wyników:
* `results/E3/20261228-183746_e3_grid_thr0.6_mh3_ma5_ecbfb4.json`
* `results/E3/20261229-165003_e3_joint_grid_selection_791efb.json`
* `results/TEST/20261206-145141_final_test_d6bcdd.json`

## `posthoc_test_a_vs_c.pdf` – Analiza po teście (nieużywana do wyboru): konfiguracje a i c na sekwencjach testu

Analiza po teście (nieużywana do wyboru): różnica wysiłku v2.1 (c − a) i MOTA (a − c) na każdej z 10 sekwencji testu; niebieski = lepsza a, pomarańczowy = lepsza c. Odpowiednik `figures/posthoc_test_a_vs_c.pdf` (notebook `99_results_overview`).

Pliki wyników:
* `results/TEST/20261206-160807_posthoc_analysis_7067e8.json`

## `e6_car_bev_ap40_distance.pdf` – AP BEV samochodów wg odległości na nuScenes mini (E6)

AP40 BEV samochodów w przedziałach odległości od LiDAR-u dla wszystkich sześciu detektorów trenowanych na KITTI, bez strojenia, na klatkach kluczowych nuScenes v1.0-mini: punkty dopasowane do układu KITTI, klin przedni ±39,75°, metryka repozytorium (IoU 0,7). Pod przedziałem liczba obiektów GT (ta sama dla wszystkich modeli). Nowy wykres.

Pliki wyników:
* `results/E6/20261207-215220_e6_nuscenes_detection_f7b34c.json`
* `results/E6/20261207-215251_e6_nuscenes_detection_70e813.json`
* `results/E6/20261207-215435_e6_nuscenes_detection_d51ec0.json`
* `results/E6/20261207-215636_e6_nuscenes_detection_66a6ce.json`
* `results/E6/20261207-215956_e6_nuscenes_detection_16eb24.json`
* `results/E6/20261207-220734_e6_nuscenes_detection_94417e.json`

## `e7_car_distance_effort_mota.pdf` – Wysiłek v2.1 i MOTA samochodów wg odległości na nuScenes mini (E7)

Stosunek wysiłku v2.1 i MOTA dla samochodów w przedziałach odległości (0–20, 20–40, > 40 m) na nuScenes v1.0-mini (klin przedni, punkty dopasowane do układu KITTI), PointPillars czysty (ziarno 666), SECOND i PV-RCNN, konfiguracje a (0,6/3/5, linia ciągła) i c (0,5/3/3, przerywana). Śledzenie na wszystkich klatkach 10 Hz, CLEAR MOT i wysiłek na klatkach kluczowych 2 Hz: wysiłek nie jest wprost porównywalny z KITTI. Opisowo, bez wyboru. Nowy wykres.

Pliki wyników:
* `results/E7/20261208-230846_e7_nuscenes_tracking_3d1580.json`

## `e8_effort_vs_tau_fix_smoothing.pdf` – Analiza po teście (nieużywana do wyboru): wysiłek v2.1 a τ_fix dla wariantów wygładzania (E8)

Analiza po teście (nieużywana do wyboru). KITTI dev, detekcje PointPillars czysty (ziarno 666), konfiguracje a i c: stosunek wysiłku v2.1 przy przesunięciu τ_fix −0,1 / 0 / +0,1 dla czterech wariantów wygładzania śladów (etap 1); dolny rząd: zmiana względem wariantu bez wygładzania; kropkowana linia = próg −2 % reguły wyboru (dotyczy tylko konfiguracji a). Po poprawce parowania skanów z etykietami regułę spełniają mediana rozmiaru i RTS + mediana rozmiaru, wybrany byłby RTS + mediana rozmiaru; E8 zamknięty po etapie 1 (decyzja z 2026-12-10, podjęta na wyniku sprzed poprawki, gdy żaden wariant nie spełniał reguły), test nieuruchamiany. Nowy wykres.

Pliki wyników:
* `results/E8/20261229-003501_e8_smoothing_stage1_0b3c24.json`
