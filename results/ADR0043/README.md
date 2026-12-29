# ADR 0043: przeliczenie wyników obejmujących sekwencję 0001

KITTI tracking 0001 nie ma skanów `000177.bin`–`000180.bin`. Do poprawki (commit `a73f8e9`) ewaluacja parowała
skany z etykietami po pozycji pliku, więc od klatki 177 etykiety 0001 były przesunięte o 4 klatki. Poprawka paruje
po numerze klatki z nazwy pliku. Tu: porównanie starych i przeliczonych przebiegów.

* Przeliczenie: CPU, detekcje z cache (metadane cache sprawdzone przed startem, żaden detektor nie ruszył),
  kod `a73f8e9` (E0–E4) i `941673e` (E8, E10: ta sama logika, dodany tylko
  `experiments/configs/E8_smoothing_adr0043.yaml`), wszystkie przebiegi `dirty: false`. Nowe identyfikatory,
  stare pliki nienadpisane.
* `compare.json`: `python -m experiments.run_adr0043_compare --pairs <pairs> --old-tables <tables sprzed> --new-tables tables`;
  74 par (stary → nowy przebieg), wszystkie zmienione wartości liczbowe (`changed_values`, bez czasów) i wszystkie
  zmienione komórki tabel `tables/*.tex`.
* Zmieniło się 14 077 z 79 727 wartości liczbowych i 462 komórki w 12 tabelach. **Żadna wartość
  per sekwencja poza 0001 się nie zmieniła** (sprawdzone na wszystkich 74 parach).
* Niezmienione tabele: `e1_val_ap40`, `e1_val_distance`, `e4_val`, `e5_warm_per_frame`, `posthoc_test_*`.
* `test_vs_dev` (`experiments-v2.16`, decyzja z 2026-12-29): wiersze dev z przebiegów przeliczonych po poprawce
  (a `ecbfb4`, b `5ea79a` — siatka E3 z `model=clean_1` zawężona do 0,6/3/5, c `4d733c`), wiersze testu bez zmian:

| przebieg | dev MOTA [%] | IDS | FRAG | v1 | v2 | v2.1 |
|---|---|---|---|---|---|---|
| a 0,6/3/5 clean_666 | 50,77 → 57,07 | 43 → 46 | 633 → 646 | 0,41 → 0,41 | 0,81 → 0,76 | 0,70 → 0,66 |
| b 0,6/3/5 clean_1 | 51,06 → 57,43 | 45 → 45 | 684 → 716 | 0,41 → 0,41 | 0,84 → 0,80 | 0,72 → 0,68 |
| c 0,5/3/3 clean_666 | 51,52 → 58,23 | 78 → 80 | 567 → 579 | 0,40 → 0,40 | 0,86 → 0,81 | 0,73 → 0,69 |

## Wybory i reguły

* **E3, reguła siatki (ADR 0034):** wybiera tę samą konfigurację **0,6 / 3 / 5** (`ecbfb4`; MOTA 50,77 → 57,07 %,
  wysiłek v2.1 0,7028 → 0,6599). Minimum v2.1 bez zmian: 0,7 / 3 / 5 (0,6984 → 0,6554). Leave-one-sequence-out:
  0,6 / 3 / 5 we wszystkich 11 przypadkach (bez zmian). Jedyna zmiana stabilności: przy tolerancji 0,03
  0,5 / 5 / 5 → 0,5 / 5 / 3 (opisowo, nieużywane do wyboru). Konfiguracja i test bez zmian.
* **E3, przegląd progu:** minima bez zmian (v1: 0,9; v2 i v2.1: 0,7; maks. MOTA: 0,5).
* **E2:** kolejność wariantów wg wysiłku v2.1 zmienia się tylko w środku (`center_distance` z 8. na 5. miejsce);
  najniższy (`min_hits=5`) i najwyższy (`motion_model=static`) bez zmian.
* **E4, wyrocznia progu (opisowo):** dla SECOND próg MOTA Car 0,5 → 0,4 i próg wysiłku v2.1 Car 0,8 → 0,7; pozostałe
  progi wyroczni bez zmian.
* **E8, reguła ADR 0036: wynik się odwraca.** Przed poprawką żaden wariant nie spełniał reguły; teraz spełniają ją
  `median_size` (0,6451 ≤ 0,98 × 0,6599 = 0,6467) i `rts_median_size` (0,6359; przy tau_fix −0,1 0,4916 ≤ 0,4921),
  reguła wybrałaby **`rts_median_size`**. E8 zamknięto po etapie 1 decyzją z 2026-12-10 na wyniku sprzed poprawki;
  testu nie uruchamiano, nic tu nie zmieniono.
* **E10, dev:** wybór bez zmian (A, s_min 0,4 przy budżecie 1; te same fronty Pareto, B i A+B bez konfiguracji w
  budżecie); pominięte obiekty 8835 → 8156 (w polu widzenia 8629 → 7944), pokrycie A s0,4 30,04 → 33,41 %.
  Test E10 (`49065e`, zamrożony z `fabc4f`) nie zawiera 0001.

## Nieprzeliczone (zawierają 0001)

| wynik | powód |
|---|---|
| E0 `daa199`, `c62091` (wszystkie 21 sekwencji), `44bea1` (sprzed przebudowy) | 14 sekwencji nakładających się ma tylko cache bez metadanych (v2.1), ADR 0028 zabrania ich użycia: wymagałoby GPU; część 0001 = nowy E0 7 czystych |
| E1 `d7fa3e`, `de05c5`, `0d01cc` (tylko 0001, sanity) | zastąpione przez przebiegi dev |
| E2/E3 z 2026-12-05 (kod `35db7a0`) | zastąpione już w `experiments-v2.8` |
| E4 nondeterminism `50f109` | wymaga ponownej detekcji na GPU |
| E5 timing | etykiety nieużywane |
| TEST `d6bcdd` (część dev) | jedyny przebieg na teście; liczby testu nietknięte (sekwencje testu bez luk), dev w nim sprzed poprawki |

## Stara → nowa: wartości główne każdego przebiegu

| wynik | stary → nowy przebieg | wartość | stara | nowa |
|---|---|---|---|---|
| E0 clean_666, 7 czystych | 4a0b80 → 2c8d2e | MOTA | 49.94 % | 56.42 % |
| E0 clean_666, 7 czystych | 4a0b80 → 2c8d2e | Car AP40 | 52.84 % | 65.86 % |
| E0 clean_666, 7 czystych | 4a0b80 → 2c8d2e | mAP40 | 45.95 % | 50.59 % |
| E0 clean_666, 7 czystych | 4a0b80 → 2c8d2e | IDS | 95 | 97 |
| E0 clean_666, 7 czystych | 4a0b80 → 2c8d2e | FN | 7216 | 6500 |
| E0 clean_666, 7 czystych | 4a0b80 → 2c8d2e | FP | 3759 | 3038 |
| E0 full_666, 7 czystych | 58b787 → b0c1a7 | MOTA | 52.53 % | 58.99 % |
| E0 full_666, 7 czystych | 58b787 → b0c1a7 | Car AP40 | 52.73 % | 65.71 % |
| E0 full_666, 7 czystych | 58b787 → b0c1a7 | mAP40 | 48.99 % | 53.53 % |
| E0 full_666, 7 czystych | 58b787 → b0c1a7 | IDS | 88 | 91 |
| E0 full_666, 7 czystych | 58b787 → b0c1a7 | FN | 6995 | 6280 |
| E0 full_666, 7 czystych | 58b787 → b0c1a7 | FP | 3414 | 2695 |
| E0 clean_1, 7 czystych | 4ef157 → d40617 | MOTA | 49.01 % | 55.53 % |
| E0 clean_1, 7 czystych | 4ef157 → d40617 | Car AP40 | 52.12 % | 65.38 % |
| E0 clean_1, 7 czystych | 4ef157 → d40617 | mAP40 | 46.07 % | 50.75 % |
| E0 clean_1, 7 czystych | 4ef157 → d40617 | IDS | 103 | 106 |
| E0 clean_1, 7 czystych | 4ef157 → d40617 | FN | 7219 | 6499 |
| E0 clean_1, 7 czystych | 4ef157 → d40617 | FP | 3954 | 3226 |
| E1 clean_666, dev | 3115f2 → a38636 | MOTA | 51.52 % | 58.23 % |
| E1 clean_666, dev | 3115f2 → a38636 | Car AP40 | 50.12 % | 61.83 % |
| E1 clean_666, dev | 3115f2 → a38636 | mAP40 | 42.03 % | 46.50 % |
| E1 clean_666, dev | 3115f2 → a38636 | IDS | 78 | 80 |
| E1 clean_666, dev | 3115f2 → a38636 | FN | 7781 | 7065 |
| E1 clean_666, dev | 3115f2 → a38636 | FP | 2496 | 1775 |
| E1 clean_1, dev | 0cd3de → 1356fb | MOTA | 51.99 % | 58.74 % |
| E1 clean_1, dev | 0cd3de → 1356fb | Car AP40 | 49.55 % | 60.32 % |
| E1 clean_1, dev | 0cd3de → 1356fb | mAP40 | 41.71 % | 45.84 % |
| E1 clean_1, dev | 0cd3de → 1356fb | IDS | 65 | 68 |
| E1 clean_1, dev | 0cd3de → 1356fb | FN | 7578 | 6858 |
| E1 clean_1, dev | 0cd3de → 1356fb | FP | 2613 | 1885 |
| E1 clean_666, 7 czystych | 9f0223 → ddcc02 | MOTA | 49.95 % | 56.43 % |
| E1 clean_666, 7 czystych | 9f0223 → ddcc02 | Car AP40 | 52.84 % | 65.86 % |
| E1 clean_666, 7 czystych | 9f0223 → ddcc02 | mAP40 | 45.95 % | 50.59 % |
| E1 clean_666, 7 czystych | 9f0223 → ddcc02 | IDS | 95 | 97 |
| E1 clean_666, 7 czystych | 9f0223 → ddcc02 | FN | 7214 | 6498 |
| E1 clean_666, 7 czystych | 9f0223 → ddcc02 | FP | 3759 | 3038 |
| E1 full_666, 7 czystych | 026284 → 97b5e9 | MOTA | 52.51 % | 58.96 % |
| E1 full_666, 7 czystych | 026284 → 97b5e9 | Car AP40 | 52.73 % | 65.71 % |
| E1 full_666, 7 czystych | 026284 → 97b5e9 | mAP40 | 48.99 % | 53.53 % |
| E1 full_666, 7 czystych | 026284 → 97b5e9 | IDS | 88 | 91 |
| E1 full_666, 7 czystych | 026284 → 97b5e9 | FN | 6995 | 6280 |
| E1 full_666, 7 czystych | 026284 → 97b5e9 | FP | 3420 | 2701 |
| E1 zoo, 7 czystych | 2e2f4d → 7d0495 | MOTA | 54.44 % | 60.99 % |
| E1 zoo, 7 czystych | 2e2f4d → 7d0495 | Car AP40 | 52.74 % | 65.91 % |
| E1 zoo, 7 czystych | 2e2f4d → 7d0495 | mAP40 | 49.82 % | 54.43 % |
| E1 zoo, 7 czystych | 2e2f4d → 7d0495 | IDS | 86 | 87 |
| E1 zoo, 7 czystych | 2e2f4d → 7d0495 | FN | 7259 | 6536 |
| E1 zoo, 7 czystych | 2e2f4d → 7d0495 | FP | 2731 | 2001 |
| E1 matching check | b0a783 → eb358b | MOTA greedy | 51.52 % | 58.23 % |
| E1 matching check | b0a783 → eb358b | MOTA hungarian | 51.52 % | 58.23 % |
| E2 e2_association=bev_iou | 1801f7 → 653d4c | MOTA | 51.60 % | 58.31 % |
| E2 e2_association=bev_iou | 1801f7 → 653d4c | Car AP40 | 50.12 % | 61.83 % |
| E2 e2_association=bev_iou | 1801f7 → 653d4c | mAP40 | 42.03 % | 46.50 % |
| E2 e2_association=bev_iou | 1801f7 → 653d4c | IDS | 77 | 79 |
| E2 e2_association=bev_iou | 1801f7 → 653d4c | FN | 7755 | 7039 |
| E2 e2_association=bev_iou | 1801f7 → 653d4c | FP | 2506 | 1785 |
| E2 e2_association=bev_iou | 1801f7 → 653d4c | wysiłek v2.1 | 0.7283 | 0.6855 |
| E2 e2_association=bev_iou | 1801f7 → 653d4c | wysiłek v2 | 0.8572 | 0.8067 |
| E2 e2_association=bev_iou | 1801f7 → 653d4c | wysiłek v1 | 0.4066 | 0.4051 |
| E2 e2_association=center_distance | 19ff3b → a44a25 | MOTA | 49.49 % | 56.64 % |
| E2 e2_association=center_distance | 19ff3b → a44a25 | Car AP40 | 50.12 % | 61.83 % |
| E2 e2_association=center_distance | 19ff3b → a44a25 | mAP40 | 42.03 % | 46.50 % |
| E2 e2_association=center_distance | 19ff3b → a44a25 | FN | 7787 | 7024 |
| E2 e2_association=center_distance | 19ff3b → a44a25 | FP | 2903 | 2135 |
| E2 e2_association=center_distance | 19ff3b → a44a25 | wysiłek v2.1 | 0.7315 | 0.6875 |
| E2 e2_association=center_distance | 19ff3b → a44a25 | wysiłek v2 | 0.8619 | 0.8104 |
| E2 e2_association=center_distance | 19ff3b → a44a25 | wysiłek v1 | 0.3997 | 0.3963 |
| E2 e2_default | a0e231 → c9b360 | MOTA | 51.52 % | 58.23 % |
| E2 e2_default | a0e231 → c9b360 | Car AP40 | 50.12 % | 61.83 % |
| E2 e2_default | a0e231 → c9b360 | mAP40 | 42.03 % | 46.50 % |
| E2 e2_default | a0e231 → c9b360 | IDS | 78 | 80 |
| E2 e2_default | a0e231 → c9b360 | FN | 7781 | 7065 |
| E2 e2_default | a0e231 → c9b360 | FP | 2496 | 1775 |
| E2 e2_default | a0e231 → c9b360 | wysiłek v2.1 | 0.7285 | 0.6857 |
| E2 e2_default | a0e231 → c9b360 | wysiłek v2 | 0.8577 | 0.8072 |
| E2 e2_default | a0e231 → c9b360 | wysiłek v1 | 0.4037 | 0.4022 |
| E2 e2_iou_threshold=0.01 | 3aadab → f6faf3 | MOTA | 51.92 % | 58.87 % |
| E2 e2_iou_threshold=0.01 | 3aadab → f6faf3 | Car AP40 | 50.12 % | 61.83 % |
| E2 e2_iou_threshold=0.01 | 3aadab → f6faf3 | mAP40 | 42.03 % | 46.50 % |
| E2 e2_iou_threshold=0.01 | 3aadab → f6faf3 | IDS | 88 | 89 |
| E2 e2_iou_threshold=0.01 | 3aadab → f6faf3 | FN | 7368 | 6626 |
| E2 e2_iou_threshold=0.01 | 3aadab → f6faf3 | FP | 2814 | 2067 |
| E2 e2_iou_threshold=0.01 | 3aadab → f6faf3 | wysiłek v2.1 | 0.7304 | 0.6877 |
| E2 e2_iou_threshold=0.01 | 3aadab → f6faf3 | wysiłek v2 | 0.8659 | 0.8156 |
| E2 e2_iou_threshold=0.01 | 3aadab → f6faf3 | wysiłek v1 | 0.4149 | 0.4125 |
| E2 e2_iou_threshold=0.25 | ddbea5 → e42c4a | MOTA | 49.61 % | 55.81 % |
| E2 e2_iou_threshold=0.25 | ddbea5 → e42c4a | Car AP40 | 50.12 % | 61.83 % |
| E2 e2_iou_threshold=0.25 | ddbea5 → e42c4a | mAP40 | 42.03 % | 46.50 % |
| E2 e2_iou_threshold=0.25 | ddbea5 → e42c4a | IDS | 120 | 121 |
| E2 e2_iou_threshold=0.25 | ddbea5 → e42c4a | FN | 8668 | 8006 |
| E2 e2_iou_threshold=0.25 | ddbea5 → e42c4a | FP | 1976 | 1309 |
| E2 e2_iou_threshold=0.25 | ddbea5 → e42c4a | wysiłek v2.1 | 0.7307 | 0.6894 |
| E2 e2_iou_threshold=0.25 | ddbea5 → e42c4a | wysiłek v2 | 0.8498 | 0.8008 |
| E2 e2_iou_threshold=0.25 | ddbea5 → e42c4a | wysiłek v1 | 0.3784 | 0.3770 |
| E2 e2_max_age=1 | bc6a6d → 2833fa | MOTA | 51.29 % | 57.87 % |
| E2 e2_max_age=1 | bc6a6d → 2833fa | Car AP40 | 50.12 % | 61.83 % |
| E2 e2_max_age=1 | bc6a6d → 2833fa | mAP40 | 42.03 % | 46.50 % |
| E2 e2_max_age=1 | bc6a6d → 2833fa | IDS | 134 | 138 |
| E2 e2_max_age=1 | bc6a6d → 2833fa | FN | 8029 | 7321 |
| E2 e2_max_age=1 | bc6a6d → 2833fa | FP | 2243 | 1536 |
| E2 e2_max_age=1 | bc6a6d → 2833fa | wysiłek v2.1 | 0.7381 | 0.6951 |
| E2 e2_max_age=1 | bc6a6d → 2833fa | wysiłek v2 | 0.8579 | 0.8073 |
| E2 e2_max_age=1 | bc6a6d → 2833fa | wysiłek v1 | 0.4119 | 0.4108 |
| E2 e2_max_age=2 | 534c75 → 431fea | MOTA | 51.42 % | 58.11 % |
| E2 e2_max_age=2 | 534c75 → 431fea | Car AP40 | 50.12 % | 61.83 % |
| E2 e2_max_age=2 | 534c75 → 431fea | mAP40 | 42.03 % | 46.50 % |
| E2 e2_max_age=2 | 534c75 → 431fea | IDS | 97 | 99 |
| E2 e2_max_age=2 | 534c75 → 431fea | FN | 7866 | 7150 |
| E2 e2_max_age=2 | 534c75 → 431fea | FP | 2414 | 1695 |
| E2 e2_max_age=2 | 534c75 → 431fea | wysiłek v2.1 | 0.7312 | 0.6884 |
| E2 e2_max_age=2 | 534c75 → 431fea | wysiłek v2 | 0.8547 | 0.8043 |
| E2 e2_max_age=2 | 534c75 → 431fea | wysiłek v1 | 0.4059 | 0.4045 |
| E2 e2_max_age=5 | c23f48 → b6df7a | MOTA | 51.57 % | 58.28 % |
| E2 e2_max_age=5 | c23f48 → b6df7a | Car AP40 | 50.12 % | 61.83 % |
| E2 e2_max_age=5 | c23f48 → b6df7a | mAP40 | 42.03 % | 46.50 % |
| E2 e2_max_age=5 | c23f48 → b6df7a | IDS | 54 | 55 |
| E2 e2_max_age=5 | c23f48 → b6df7a | FN | 7695 | 6978 |
| E2 e2_max_age=5 | c23f48 → b6df7a | FP | 2597 | 1875 |
| E2 e2_max_age=5 | c23f48 → b6df7a | wysiłek v2.1 | 0.7272 | 0.6843 |
| E2 e2_max_age=5 | c23f48 → b6df7a | wysiłek v2 | 0.8545 | 0.8041 |
| E2 e2_max_age=5 | c23f48 → b6df7a | wysiłek v1 | 0.4073 | 0.4058 |
| E2 e2_min_hits=1 | 93a019 → 037419 | MOTA | 43.58 % | 50.85 % |
| E2 e2_min_hits=1 | 93a019 → 037419 | Car AP40 | 50.12 % | 61.83 % |
| E2 e2_min_hits=1 | 93a019 → 037419 | mAP40 | 42.03 % | 46.50 % |
| E2 e2_min_hits=1 | 93a019 → 037419 | IDS | 792 | 841 |
| E2 e2_min_hits=1 | 93a019 → 037419 | FN | 6416 | 5615 |
| E2 e2_min_hits=1 | 93a019 → 037419 | FP | 4844 | 4038 |
| E2 e2_min_hits=1 | 93a019 → 037419 | wysiłek v2.1 | 1.0927 | 1.0483 |
| E2 e2_min_hits=1 | 93a019 → 037419 | wysiłek v2 | 1.2661 | 1.2145 |
| E2 e2_min_hits=1 | 93a019 → 037419 | wysiłek v1 | 0.5290 | 0.5241 |
| E2 e2_min_hits=2 | 4377aa → e2f947 | MOTA | 51.18 % | 58.08 % |
| E2 e2_min_hits=2 | 4377aa → e2f947 | Car AP40 | 50.12 % | 61.83 % |
| E2 e2_min_hits=2 | 4377aa → e2f947 | mAP40 | 42.03 % | 46.50 % |
| E2 e2_min_hits=2 | 4377aa → e2f947 | IDS | 127 | 131 |
| E2 e2_min_hits=2 | 4377aa → e2f947 | FN | 7417 | 6679 |
| E2 e2_min_hits=2 | 4377aa → e2f947 | FP | 2885 | 2142 |
| E2 e2_min_hits=2 | 4377aa → e2f947 | wysiłek v2.1 | 0.7542 | 0.7118 |
| E2 e2_min_hits=2 | 4377aa → e2f947 | wysiłek v2 | 0.8934 | 0.8433 |
| E2 e2_min_hits=2 | 4377aa → e2f947 | wysiłek v1 | 0.4224 | 0.4201 |
| E2 e2_min_hits=5 | 29a97d → ce2a37 | MOTA | 51.11 % | 57.38 % |
| E2 e2_min_hits=5 | 29a97d → ce2a37 | Car AP40 | 50.12 % | 61.83 % |
| E2 e2_min_hits=5 | 29a97d → ce2a37 | mAP40 | 42.03 % | 46.50 % |
| E2 e2_min_hits=5 | 29a97d → ce2a37 | IDS | 54 | 56 |
| E2 e2_min_hits=5 | 29a97d → ce2a37 | FN | 8375 | 7705 |
| E2 e2_min_hits=5 | 29a97d → ce2a37 | FP | 2015 | 1340 |
| E2 e2_min_hits=5 | 29a97d → ce2a37 | wysiłek v2.1 | 0.7176 | 0.6747 |
| E2 e2_min_hits=5 | 29a97d → ce2a37 | wysiłek v2 | 0.8335 | 0.7828 |
| E2 e2_min_hits=5 | 29a97d → ce2a37 | wysiłek v1 | 0.4067 | 0.4071 |
| E2 e2_motion_model=static | adb40c → 04f347 | MOTA | 39.16 % | 43.77 % |
| E2 e2_motion_model=static | adb40c → 04f347 | Car AP40 | 50.12 % | 61.83 % |
| E2 e2_motion_model=static | adb40c → 04f347 | mAP40 | 42.03 % | 46.50 % |
| E2 e2_motion_model=static | adb40c → 04f347 | IDS | 612 | 686 |
| E2 e2_motion_model=static | adb40c → 04f347 | FN | 9986 | 9451 |
| E2 e2_motion_model=static | adb40c → 04f347 | FP | 2398 | 1869 |
| E2 e2_motion_model=static | adb40c → 04f347 | wysiłek v2.1 | 1.1393 | 1.1385 |
| E2 e2_motion_model=static | adb40c → 04f347 | wysiłek v2 | 1.5386 | 1.5480 |
| E2 e2_motion_model=static | adb40c → 04f347 | wysiłek v1 | 0.6819 | 0.6985 |
| E2 e2_size_ema=False | 58b472 → 8cd815 | MOTA | 51.46 % | 58.15 % |
| E2 e2_size_ema=False | 58b472 → 8cd815 | Car AP40 | 50.12 % | 61.83 % |
| E2 e2_size_ema=False | 58b472 → 8cd815 | mAP40 | 42.03 % | 46.50 % |
| E2 e2_size_ema=False | 58b472 → 8cd815 | IDS | 77 | 79 |
| E2 e2_size_ema=False | 58b472 → 8cd815 | FN | 7793 | 7078 |
| E2 e2_size_ema=False | 58b472 → 8cd815 | FP | 2499 | 1779 |
| E2 e2_size_ema=False | 58b472 → 8cd815 | wysiłek v2.1 | 0.7435 | 0.7013 |
| E2 e2_size_ema=False | 58b472 → 8cd815 | wysiłek v2 | 0.8775 | 0.8275 |
| E2 e2_size_ema=False | 58b472 → 8cd815 | wysiłek v1 | 0.4085 | 0.4072 |
| E3 próg e3_thr0.1 | 996a67 → b90e8b | MOTA | -57.69 % | -49.98 % |
| E3 próg e3_thr0.1 | 996a67 → b90e8b | Car AP40 | 50.12 % | 61.83 % |
| E3 próg e3_thr0.1 | 996a67 → b90e8b | mAP40 | 42.03 % | 46.50 % |
| E3 próg e3_thr0.1 | 996a67 → b90e8b | IDS | 108 | 112 |
| E3 próg e3_thr0.1 | 996a67 → b90e8b | FN | 5221 | 4398 |
| E3 próg e3_thr0.1 | 996a67 → b90e8b | FP | 28355 | 27515 |
| E3 próg e3_thr0.1 | 996a67 → b90e8b | wysiłek v2.1 | 1.4380 | 1.3995 |
| E3 próg e3_thr0.1 | 996a67 → b90e8b | wysiłek v2 | 1.6232 | 1.5763 |
| E3 próg e3_thr0.1 | 996a67 → b90e8b | wysiłek v1 | 0.5821 | 0.5788 |
| E3 próg e3_thr0.2 | d13e7e → 45d3c9 | MOTA | 14.01 % | 21.58 % |
| E3 próg e3_thr0.2 | d13e7e → 45d3c9 | Car AP40 | 50.12 % | 61.83 % |
| E3 próg e3_thr0.2 | d13e7e → 45d3c9 | mAP40 | 42.03 % | 46.50 % |
| E3 próg e3_thr0.2 | d13e7e → 45d3c9 | IDS | 97 | 100 |
| E3 próg e3_thr0.2 | d13e7e → 45d3c9 | FN | 5532 | 4727 |
| E3 próg e3_thr0.2 | d13e7e → 45d3c9 | FP | 12739 | 11917 |
| E3 próg e3_thr0.2 | d13e7e → 45d3c9 | wysiłek v2.1 | 0.9728 | 0.9334 |
| E3 próg e3_thr0.2 | d13e7e → 45d3c9 | wysiłek v2 | 1.1541 | 1.1062 |
| E3 próg e3_thr0.2 | d13e7e → 45d3c9 | wysiłek v1 | 0.4522 | 0.4489 |
| E3 próg e3_thr0.3 | 930007 → cdf332 | MOTA | 37.35 % | 44.76 % |
| E3 próg e3_thr0.3 | 930007 → cdf332 | Car AP40 | 50.12 % | 61.83 % |
| E3 próg e3_thr0.3 | 930007 → cdf332 | mAP40 | 42.03 % | 46.50 % |
| E3 próg e3_thr0.3 | 930007 → cdf332 | IDS | 82 | 84 |
| E3 próg e3_thr0.3 | 930007 → cdf332 | FN | 6073 | 5287 |
| E3 próg e3_thr0.3 | 930007 → cdf332 | FP | 7228 | 6425 |
| E3 próg e3_thr0.3 | 930007 → cdf332 | wysiłek v2.1 | 0.8299 | 0.7895 |
| E3 próg e3_thr0.3 | 930007 → cdf332 | wysiłek v2 | 0.9980 | 0.9507 |
| E3 próg e3_thr0.3 | 930007 → cdf332 | wysiłek v1 | 0.4189 | 0.4160 |
| E3 próg e3_thr0.4 | 2132d0 → 2f0e58 | MOTA | 47.19 % | 54.30 % |
| E3 próg e3_thr0.4 | 2132d0 → 2f0e58 | Car AP40 | 50.12 % | 61.83 % |
| E3 próg e3_thr0.4 | 2132d0 → 2f0e58 | mAP40 | 42.03 % | 46.50 % |
| E3 próg e3_thr0.4 | 2132d0 → 2f0e58 | IDS | 80 | 83 |
| E3 próg e3_thr0.4 | 2132d0 → 2f0e58 | FN | 6862 | 6107 |
| E3 próg e3_thr0.4 | 2132d0 → 2f0e58 | FP | 4338 | 3569 |
| E3 próg e3_thr0.4 | 2132d0 → 2f0e58 | wysiłek v2.1 | 0.7679 | 0.7269 |
| E3 próg e3_thr0.4 | 2132d0 → 2f0e58 | wysiłek v2 | 0.9124 | 0.8649 |
| E3 próg e3_thr0.4 | 2132d0 → 2f0e58 | wysiłek v1 | 0.4139 | 0.4116 |
| E3 próg e3_thr0.5 | e1c7f9 → 86afc5 | MOTA | 51.52 % | 58.23 % |
| E3 próg e3_thr0.5 | e1c7f9 → 86afc5 | Car AP40 | 50.12 % | 61.83 % |
| E3 próg e3_thr0.5 | e1c7f9 → 86afc5 | mAP40 | 42.03 % | 46.50 % |
| E3 próg e3_thr0.5 | e1c7f9 → 86afc5 | IDS | 78 | 80 |
| E3 próg e3_thr0.5 | e1c7f9 → 86afc5 | FN | 7781 | 7065 |
| E3 próg e3_thr0.5 | e1c7f9 → 86afc5 | FP | 2496 | 1775 |
| E3 próg e3_thr0.5 | e1c7f9 → 86afc5 | wysiłek v2.1 | 0.7285 | 0.6857 |
| E3 próg e3_thr0.5 | e1c7f9 → 86afc5 | wysiłek v2 | 0.8577 | 0.8072 |
| E3 próg e3_thr0.5 | e1c7f9 → 86afc5 | wysiłek v1 | 0.4037 | 0.4022 |
| E3 próg e3_thr0.6 | 3a0fd0 → 3a40e8 | MOTA | 50.61 % | 56.88 % |
| E3 próg e3_thr0.6 | 3a0fd0 → 3a40e8 | Car AP40 | 50.12 % | 61.83 % |
| E3 próg e3_thr0.6 | 3a0fd0 → 3a40e8 | mAP40 | 42.03 % | 46.50 % |
| E3 próg e3_thr0.6 | 3a0fd0 → 3a40e8 | IDS | 64 | 68 |
| E3 próg e3_thr0.6 | 3a0fd0 → 3a40e8 | FN | 8910 | 8234 |
| E3 próg e3_thr0.6 | 3a0fd0 → 3a40e8 | FP | 1577 | 906 |
| E3 próg e3_thr0.6 | 3a0fd0 → 3a40e8 | wysiłek v2.1 | 0.7065 | 0.6635 |
| E3 próg e3_thr0.6 | 3a0fd0 → 3a40e8 | wysiłek v2 | 0.8113 | 0.7606 |
| E3 próg e3_thr0.6 | 3a0fd0 → 3a40e8 | wysiłek v1 | 0.4097 | 0.4099 |
| E3 próg e3_thr0.7 | 608457 → 120532 | MOTA | 46.12 % | 51.73 % |
| E3 próg e3_thr0.7 | 608457 → 120532 | Car AP40 | 50.12 % | 61.83 % |
| E3 próg e3_thr0.7 | 608457 → 120532 | mAP40 | 42.03 % | 46.50 % |
| E3 próg e3_thr0.7 | 608457 → 120532 | IDS | 75 | 79 |
| E3 próg e3_thr0.7 | 608457 → 120532 | FN | 10410 | 9804 |
| E3 próg e3_thr0.7 | 608457 → 120532 | FP | 1025 | 425 |
| E3 próg e3_thr0.7 | 608457 → 120532 | wysiłek v2.1 | 0.7001 | 0.6572 |
| E3 próg e3_thr0.7 | 608457 → 120532 | wysiłek v2 | 0.7855 | 0.7358 |
| E3 próg e3_thr0.7 | 608457 → 120532 | wysiłek v1 | 0.4335 | 0.4361 |
| E3 próg e3_thr0.8 | 776089 → df022b | MOTA | 36.60 % | 41.02 % |
| E3 próg e3_thr0.8 | 776089 → df022b | Car AP40 | 50.12 % | 61.83 % |
| E3 próg e3_thr0.8 | 776089 → df022b | mAP40 | 42.03 % | 46.50 % |
| E3 próg e3_thr0.8 | 776089 → df022b | IDS | 57 | 61 |
| E3 próg e3_thr0.8 | 776089 → df022b | FN | 12870 | 12390 |
| E3 próg e3_thr0.8 | 776089 → df022b | FP | 616 | 144 |
| E3 próg e3_thr0.8 | 776089 → df022b | wysiłek v2.1 | 0.7300 | 0.6914 |
| E3 próg e3_thr0.8 | 776089 → df022b | wysiłek v2 | 0.7864 | 0.7412 |
| E3 próg e3_thr0.8 | 776089 → df022b | wysiłek v1 | 0.4586 | 0.4719 |
| E3 próg e3_thr0.9 | 6367ca → 2d57ca | MOTA | 24.40 % | 27.18 % |
| E3 próg e3_thr0.9 | 6367ca → 2d57ca | Car AP40 | 50.12 % | 61.83 % |
| E3 próg e3_thr0.9 | 6367ca → 2d57ca | mAP40 | 42.03 % | 46.50 % |
| E3 próg e3_thr0.9 | 6367ca → 2d57ca | IDS | 47 | 50 |
| E3 próg e3_thr0.9 | 6367ca → 2d57ca | FN | 15790 | 15485 |
| E3 próg e3_thr0.9 | 6367ca → 2d57ca | FP | 312 | 15 |
| E3 próg e3_thr0.9 | 6367ca → 2d57ca | wysiłek v2.1 | 0.7907 | 0.7601 |
| E3 próg e3_thr0.9 | 6367ca → 2d57ca | wysiłek v2 | 0.8148 | 0.7777 |
| E3 próg e3_thr0.9 | 6367ca → 2d57ca | wysiłek v1 | 0.3829 | 0.3996 |
| E3 siatka e3_grid_thr0.5_mh3_ma2 | 73f806 → 6f2daa | MOTA | 51.42 % | 58.11 % |
| E3 siatka e3_grid_thr0.5_mh3_ma2 | 73f806 → 6f2daa | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.5_mh3_ma2 | 73f806 → 6f2daa | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.5_mh3_ma2 | 73f806 → 6f2daa | IDS | 97 | 99 |
| E3 siatka e3_grid_thr0.5_mh3_ma2 | 73f806 → 6f2daa | FN | 7866 | 7150 |
| E3 siatka e3_grid_thr0.5_mh3_ma2 | 73f806 → 6f2daa | FP | 2414 | 1695 |
| E3 siatka e3_grid_thr0.5_mh3_ma2 | 73f806 → 6f2daa | wysiłek v2.1 | 0.7312 | 0.6884 |
| E3 siatka e3_grid_thr0.5_mh3_ma2 | 73f806 → 6f2daa | wysiłek v2 | 0.8547 | 0.8043 |
| E3 siatka e3_grid_thr0.5_mh3_ma2 | 73f806 → 6f2daa | wysiłek v1 | 0.4059 | 0.4045 |
| E3 siatka e3_grid_thr0.5_mh3_ma3 | 5a688b → 4d733c | MOTA | 51.52 % | 58.23 % |
| E3 siatka e3_grid_thr0.5_mh3_ma3 | 5a688b → 4d733c | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.5_mh3_ma3 | 5a688b → 4d733c | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.5_mh3_ma3 | 5a688b → 4d733c | IDS | 78 | 80 |
| E3 siatka e3_grid_thr0.5_mh3_ma3 | 5a688b → 4d733c | FN | 7781 | 7065 |
| E3 siatka e3_grid_thr0.5_mh3_ma3 | 5a688b → 4d733c | FP | 2496 | 1775 |
| E3 siatka e3_grid_thr0.5_mh3_ma3 | 5a688b → 4d733c | wysiłek v2.1 | 0.7285 | 0.6857 |
| E3 siatka e3_grid_thr0.5_mh3_ma3 | 5a688b → 4d733c | wysiłek v2 | 0.8577 | 0.8072 |
| E3 siatka e3_grid_thr0.5_mh3_ma3 | 5a688b → 4d733c | wysiłek v1 | 0.4037 | 0.4022 |
| E3 siatka e3_grid_thr0.5_mh3_ma5 | 1dc6a4 → 38edc6 | MOTA | 51.57 % | 58.28 % |
| E3 siatka e3_grid_thr0.5_mh3_ma5 | 1dc6a4 → 38edc6 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.5_mh3_ma5 | 1dc6a4 → 38edc6 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.5_mh3_ma5 | 1dc6a4 → 38edc6 | IDS | 54 | 55 |
| E3 siatka e3_grid_thr0.5_mh3_ma5 | 1dc6a4 → 38edc6 | FN | 7695 | 6978 |
| E3 siatka e3_grid_thr0.5_mh3_ma5 | 1dc6a4 → 38edc6 | FP | 2597 | 1875 |
| E3 siatka e3_grid_thr0.5_mh3_ma5 | 1dc6a4 → 38edc6 | wysiłek v2.1 | 0.7272 | 0.6843 |
| E3 siatka e3_grid_thr0.5_mh3_ma5 | 1dc6a4 → 38edc6 | wysiłek v2 | 0.8545 | 0.8041 |
| E3 siatka e3_grid_thr0.5_mh3_ma5 | 1dc6a4 → 38edc6 | wysiłek v1 | 0.4073 | 0.4058 |
| E3 siatka e3_grid_thr0.5_mh5_ma2 | 092759 → 3cd438 | MOTA | 50.87 % | 57.12 % |
| E3 siatka e3_grid_thr0.5_mh5_ma2 | 092759 → 3cd438 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.5_mh5_ma2 | 092759 → 3cd438 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.5_mh5_ma2 | 092759 → 3cd438 | IDS | 69 | 72 |
| E3 siatka e3_grid_thr0.5_mh5_ma2 | 092759 → 3cd438 | FN | 8495 | 7825 |
| E3 siatka e3_grid_thr0.5_mh5_ma2 | 092759 → 3cd438 | FP | 1930 | 1259 |
| E3 siatka e3_grid_thr0.5_mh5_ma2 | 092759 → 3cd438 | wysiłek v2.1 | 0.7191 | 0.6763 |
| E3 siatka e3_grid_thr0.5_mh5_ma2 | 092759 → 3cd438 | wysiłek v2 | 0.8283 | 0.7779 |
| E3 siatka e3_grid_thr0.5_mh5_ma2 | 092759 → 3cd438 | wysiłek v1 | 0.4043 | 0.4049 |
| E3 siatka e3_grid_thr0.5_mh5_ma3 | f75669 → 437df6 | MOTA | 51.11 % | 57.38 % |
| E3 siatka e3_grid_thr0.5_mh5_ma3 | f75669 → 437df6 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.5_mh5_ma3 | f75669 → 437df6 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.5_mh5_ma3 | f75669 → 437df6 | IDS | 54 | 56 |
| E3 siatka e3_grid_thr0.5_mh5_ma3 | f75669 → 437df6 | FN | 8375 | 7705 |
| E3 siatka e3_grid_thr0.5_mh5_ma3 | f75669 → 437df6 | FP | 2015 | 1340 |
| E3 siatka e3_grid_thr0.5_mh5_ma3 | f75669 → 437df6 | wysiłek v2.1 | 0.7176 | 0.6747 |
| E3 siatka e3_grid_thr0.5_mh5_ma3 | f75669 → 437df6 | wysiłek v2 | 0.8335 | 0.7828 |
| E3 siatka e3_grid_thr0.5_mh5_ma3 | f75669 → 437df6 | wysiłek v1 | 0.4067 | 0.4071 |
| E3 siatka e3_grid_thr0.5_mh5_ma5 | 51b01a → 389a2d | MOTA | 51.26 % | 57.56 % |
| E3 siatka e3_grid_thr0.5_mh5_ma5 | 51b01a → 389a2d | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.5_mh5_ma5 | 51b01a → 389a2d | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.5_mh5_ma5 | 51b01a → 389a2d | IDS | 38 | 39 |
| E3 siatka e3_grid_thr0.5_mh5_ma5 | 51b01a → 389a2d | FN | 8243 | 7570 |
| E3 siatka e3_grid_thr0.5_mh5_ma5 | 51b01a → 389a2d | FP | 2131 | 1453 |
| E3 siatka e3_grid_thr0.5_mh5_ma5 | 51b01a → 389a2d | wysiłek v2.1 | 0.7191 | 0.6764 |
| E3 siatka e3_grid_thr0.5_mh5_ma5 | 51b01a → 389a2d | wysiłek v2 | 0.8350 | 0.7846 |
| E3 siatka e3_grid_thr0.5_mh5_ma5 | 51b01a → 389a2d | wysiłek v1 | 0.4111 | 0.4115 |
| E3 siatka e3_grid_thr0.6_mh3_ma2 | d1e140 → 2e5f29 | MOTA | 50.37 % | 56.62 % |
| E3 siatka e3_grid_thr0.6_mh3_ma2 | d1e140 → 2e5f29 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.6_mh3_ma2 | d1e140 → 2e5f29 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.6_mh3_ma2 | d1e140 → 2e5f29 | IDS | 81 | 86 |
| E3 siatka e3_grid_thr0.6_mh3_ma2 | d1e140 → 2e5f29 | FN | 8980 | 8306 |
| E3 siatka e3_grid_thr0.6_mh3_ma2 | d1e140 → 2e5f29 | FP | 1540 | 871 |
| E3 siatka e3_grid_thr0.6_mh3_ma2 | d1e140 → 2e5f29 | wysiłek v2.1 | 0.7078 | 0.6650 |
| E3 siatka e3_grid_thr0.6_mh3_ma2 | d1e140 → 2e5f29 | wysiłek v2 | 0.8119 | 0.7614 |
| E3 siatka e3_grid_thr0.6_mh3_ma2 | d1e140 → 2e5f29 | wysiłek v1 | 0.4130 | 0.4132 |
| E3 siatka e3_grid_thr0.6_mh3_ma3 | 592057 → 7e81a8 | MOTA | 50.61 % | 56.88 % |
| E3 siatka e3_grid_thr0.6_mh3_ma3 | 592057 → 7e81a8 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.6_mh3_ma3 | 592057 → 7e81a8 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.6_mh3_ma3 | 592057 → 7e81a8 | IDS | 64 | 68 |
| E3 siatka e3_grid_thr0.6_mh3_ma3 | 592057 → 7e81a8 | FN | 8910 | 8234 |
| E3 siatka e3_grid_thr0.6_mh3_ma3 | 592057 → 7e81a8 | FP | 1577 | 906 |
| E3 siatka e3_grid_thr0.6_mh3_ma3 | 592057 → 7e81a8 | wysiłek v2.1 | 0.7065 | 0.6635 |
| E3 siatka e3_grid_thr0.6_mh3_ma3 | 592057 → 7e81a8 | wysiłek v2 | 0.8113 | 0.7606 |
| E3 siatka e3_grid_thr0.6_mh3_ma3 | 592057 → 7e81a8 | wysiłek v1 | 0.4097 | 0.4099 |
| E3 siatka e3_grid_thr0.6_mh3_ma5 | a780e2 → ecbfb4 | MOTA | 50.77 % | 57.07 % |
| E3 siatka e3_grid_thr0.6_mh3_ma5 | a780e2 → ecbfb4 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.6_mh3_ma5 | a780e2 → ecbfb4 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.6_mh3_ma5 | a780e2 → ecbfb4 | IDS | 43 | 46 |
| E3 siatka e3_grid_thr0.6_mh3_ma5 | a780e2 → ecbfb4 | FN | 8835 | 8156 |
| E3 siatka e3_grid_thr0.6_mh3_ma5 | a780e2 → ecbfb4 | FP | 1639 | 965 |
| E3 siatka e3_grid_thr0.6_mh3_ma5 | a780e2 → ecbfb4 | wysiłek v2.1 | 0.7028 | 0.6599 |
| E3 siatka e3_grid_thr0.6_mh3_ma5 | a780e2 → ecbfb4 | wysiłek v2 | 0.8079 | 0.7575 |
| E3 siatka e3_grid_thr0.6_mh3_ma5 | a780e2 → ecbfb4 | wysiłek v1 | 0.4066 | 0.4068 |
| E3 siatka e3_grid_thr0.6_mh5_ma2 | 08e8b3 → de3453 | MOTA | 49.01 % | 54.79 % |
| E3 siatka e3_grid_thr0.6_mh5_ma2 | 08e8b3 → de3453 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.6_mh5_ma2 | 08e8b3 → de3453 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.6_mh5_ma2 | 08e8b3 → de3453 | IDS | 63 | 67 |
| E3 siatka e3_grid_thr0.6_mh5_ma2 | 08e8b3 → de3453 | FN | 9621 | 8996 |
| E3 siatka e3_grid_thr0.6_mh5_ma2 | 08e8b3 → de3453 | FP | 1208 | 590 |
| E3 siatka e3_grid_thr0.6_mh5_ma2 | 08e8b3 → de3453 | wysiłek v2.1 | 0.7013 | 0.6586 |
| E3 siatka e3_grid_thr0.6_mh5_ma2 | 08e8b3 → de3453 | wysiłek v2 | 0.7934 | 0.7427 |
| E3 siatka e3_grid_thr0.6_mh5_ma2 | 08e8b3 → de3453 | wysiłek v1 | 0.4188 | 0.4246 |
| E3 siatka e3_grid_thr0.6_mh5_ma3 | 3d2443 → c6e3f0 | MOTA | 49.48 % | 55.30 % |
| E3 siatka e3_grid_thr0.6_mh5_ma3 | 3d2443 → c6e3f0 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.6_mh5_ma3 | 3d2443 → c6e3f0 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.6_mh5_ma3 | 3d2443 → c6e3f0 | IDS | 44 | 47 |
| E3 siatka e3_grid_thr0.6_mh5_ma3 | 3d2443 → c6e3f0 | FN | 9505 | 8876 |
| E3 siatka e3_grid_thr0.6_mh5_ma3 | 3d2443 → c6e3f0 | FP | 1243 | 621 |
| E3 siatka e3_grid_thr0.6_mh5_ma3 | 3d2443 → c6e3f0 | wysiłek v2.1 | 0.7006 | 0.6577 |
| E3 siatka e3_grid_thr0.6_mh5_ma3 | 3d2443 → c6e3f0 | wysiłek v2 | 0.7936 | 0.7427 |
| E3 siatka e3_grid_thr0.6_mh5_ma3 | 3d2443 → c6e3f0 | wysiłek v1 | 0.4155 | 0.4212 |
| E3 siatka e3_grid_thr0.6_mh5_ma5 | d0c75d → dc15a9 | MOTA | 49.76 % | 55.64 % |
| E3 siatka e3_grid_thr0.6_mh5_ma5 | d0c75d → dc15a9 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.6_mh5_ma5 | d0c75d → dc15a9 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.6_mh5_ma5 | d0c75d → dc15a9 | IDS | 28 | 30 |
| E3 siatka e3_grid_thr0.6_mh5_ma5 | d0c75d → dc15a9 | FN | 9386 | 8752 |
| E3 siatka e3_grid_thr0.6_mh5_ma5 | d0c75d → dc15a9 | FP | 1318 | 691 |
| E3 siatka e3_grid_thr0.6_mh5_ma5 | d0c75d → dc15a9 | wysiłek v2.1 | 0.6991 | 0.6564 |
| E3 siatka e3_grid_thr0.6_mh5_ma5 | d0c75d → dc15a9 | wysiłek v2 | 0.7938 | 0.7432 |
| E3 siatka e3_grid_thr0.6_mh5_ma5 | d0c75d → dc15a9 | wysiłek v1 | 0.4123 | 0.4179 |
| E3 siatka e3_grid_thr0.7_mh3_ma2 | b50a3b → bf6ae1 | MOTA | 45.50 % | 51.10 % |
| E3 siatka e3_grid_thr0.7_mh3_ma2 | b50a3b → bf6ae1 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.7_mh3_ma2 | b50a3b → bf6ae1 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.7_mh3_ma2 | b50a3b → bf6ae1 | IDS | 105 | 110 |
| E3 siatka e3_grid_thr0.7_mh3_ma2 | b50a3b → bf6ae1 | FN | 10524 | 9919 |
| E3 siatka e3_grid_thr0.7_mh3_ma2 | b50a3b → bf6ae1 | FP | 1012 | 413 |
| E3 siatka e3_grid_thr0.7_mh3_ma2 | b50a3b → bf6ae1 | wysiłek v2.1 | 0.7041 | 0.6618 |
| E3 siatka e3_grid_thr0.7_mh3_ma2 | b50a3b → bf6ae1 | wysiłek v2 | 0.7876 | 0.7385 |
| E3 siatka e3_grid_thr0.7_mh3_ma2 | b50a3b → bf6ae1 | wysiłek v1 | 0.4392 | 0.4419 |
| E3 siatka e3_grid_thr0.7_mh3_ma3 | 3812c0 → d8ffef | MOTA | 46.12 % | 51.73 % |
| E3 siatka e3_grid_thr0.7_mh3_ma3 | 3812c0 → d8ffef | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.7_mh3_ma3 | 3812c0 → d8ffef | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.7_mh3_ma3 | 3812c0 → d8ffef | IDS | 75 | 79 |
| E3 siatka e3_grid_thr0.7_mh3_ma3 | 3812c0 → d8ffef | FN | 10410 | 9804 |
| E3 siatka e3_grid_thr0.7_mh3_ma3 | 3812c0 → d8ffef | FP | 1025 | 425 |
| E3 siatka e3_grid_thr0.7_mh3_ma3 | 3812c0 → d8ffef | wysiłek v2.1 | 0.7001 | 0.6572 |
| E3 siatka e3_grid_thr0.7_mh3_ma3 | 3812c0 → d8ffef | wysiłek v2 | 0.7855 | 0.7358 |
| E3 siatka e3_grid_thr0.7_mh3_ma3 | 3812c0 → d8ffef | wysiłek v1 | 0.4335 | 0.4361 |
| E3 siatka e3_grid_thr0.7_mh3_ma5 | 8c8267 → 4a9334 | MOTA | 46.70 % | 52.36 % |
| E3 siatka e3_grid_thr0.7_mh3_ma5 | 8c8267 → 4a9334 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.7_mh3_ma5 | 8c8267 → 4a9334 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.7_mh3_ma5 | 8c8267 → 4a9334 | IDS | 35 | 38 |
| E3 siatka e3_grid_thr0.7_mh3_ma5 | 8c8267 → 4a9334 | FN | 10292 | 9681 |
| E3 siatka e3_grid_thr0.7_mh3_ma5 | 8c8267 → 4a9334 | FP | 1058 | 453 |
| E3 siatka e3_grid_thr0.7_mh3_ma5 | 8c8267 → 4a9334 | wysiłek v2.1 | 0.6984 | 0.6554 |
| E3 siatka e3_grid_thr0.7_mh3_ma5 | 8c8267 → 4a9334 | wysiłek v2 | 0.7825 | 0.7326 |
| E3 siatka e3_grid_thr0.7_mh3_ma5 | 8c8267 → 4a9334 | wysiłek v1 | 0.4283 | 0.4305 |
| E3 siatka e3_grid_thr0.7_mh5_ma2 | 1a71e3 → bbf5f8 | MOTA | 43.10 % | 48.22 % |
| E3 siatka e3_grid_thr0.7_mh5_ma2 | 1a71e3 → bbf5f8 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.7_mh5_ma2 | 1a71e3 → bbf5f8 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.7_mh5_ma2 | 1a71e3 → bbf5f8 | IDS | 77 | 82 |
| E3 siatka e3_grid_thr0.7_mh5_ma2 | 1a71e3 → bbf5f8 | FN | 11248 | 10693 |
| E3 siatka e3_grid_thr0.7_mh5_ma2 | 1a71e3 → bbf5f8 | FP | 829 | 282 |
| E3 siatka e3_grid_thr0.7_mh5_ma2 | 1a71e3 → bbf5f8 | wysiłek v2.1 | 0.7119 | 0.6699 |
| E3 siatka e3_grid_thr0.7_mh5_ma2 | 1a71e3 → bbf5f8 | wysiłek v2 | 0.7860 | 0.7380 |
| E3 siatka e3_grid_thr0.7_mh5_ma2 | 1a71e3 → bbf5f8 | wysiłek v1 | 0.4305 | 0.4394 |
| E3 siatka e3_grid_thr0.7_mh5_ma3 | d44aaf → 65d7f6 | MOTA | 43.94 % | 49.10 % |
| E3 siatka e3_grid_thr0.7_mh5_ma3 | d44aaf → 65d7f6 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.7_mh5_ma3 | d44aaf → 65d7f6 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.7_mh5_ma3 | d44aaf → 65d7f6 | IDS | 52 | 56 |
| E3 siatka e3_grid_thr0.7_mh5_ma3 | d44aaf → 65d7f6 | FN | 11078 | 10519 |
| E3 siatka e3_grid_thr0.7_mh5_ma3 | d44aaf → 65d7f6 | FP | 845 | 294 |
| E3 siatka e3_grid_thr0.7_mh5_ma3 | d44aaf → 65d7f6 | wysiłek v2.1 | 0.7051 | 0.6628 |
| E3 siatka e3_grid_thr0.7_mh5_ma3 | d44aaf → 65d7f6 | wysiłek v2 | 0.7817 | 0.7331 |
| E3 siatka e3_grid_thr0.7_mh5_ma3 | d44aaf → 65d7f6 | wysiłek v1 | 0.4241 | 0.4326 |
| E3 siatka e3_grid_thr0.7_mh5_ma5 | 630ec5 → 4f3a49 | MOTA | 44.81 % | 50.04 % |
| E3 siatka e3_grid_thr0.7_mh5_ma5 | 630ec5 → 4f3a49 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.7_mh5_ma5 | 630ec5 → 4f3a49 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.7_mh5_ma5 | 630ec5 → 4f3a49 | IDS | 27 | 30 |
| E3 siatka e3_grid_thr0.7_mh5_ma5 | 630ec5 → 4f3a49 | FN | 10885 | 10319 |
| E3 siatka e3_grid_thr0.7_mh5_ma5 | 630ec5 → 4f3a49 | FP | 878 | 320 |
| E3 siatka e3_grid_thr0.7_mh5_ma5 | 630ec5 → 4f3a49 | wysiłek v2.1 | 0.7011 | 0.6586 |
| E3 siatka e3_grid_thr0.7_mh5_ma5 | 630ec5 → 4f3a49 | wysiłek v2 | 0.7778 | 0.7291 |
| E3 siatka e3_grid_thr0.7_mh5_ma5 | 630ec5 → 4f3a49 | wysiłek v1 | 0.4265 | 0.4347 |
| E3 siatka e3_grid_thr0.8_mh3_ma2 | 846619 → e42ff5 | MOTA | 36.15 % | 40.50 % |
| E3 siatka e3_grid_thr0.8_mh3_ma2 | 846619 → e42ff5 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.8_mh3_ma2 | 846619 → e42ff5 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.8_mh3_ma2 | 846619 → e42ff5 | IDS | 77 | 82 |
| E3 siatka e3_grid_thr0.8_mh3_ma2 | 846619 → e42ff5 | FN | 12958 | 12484 |
| E3 siatka e3_grid_thr0.8_mh3_ma2 | 846619 → e42ff5 | FP | 604 | 138 |
| E3 siatka e3_grid_thr0.8_mh3_ma2 | 846619 → e42ff5 | wysiłek v2.1 | 0.7354 | 0.6975 |
| E3 siatka e3_grid_thr0.8_mh3_ma2 | 846619 → e42ff5 | wysiłek v2 | 0.7909 | 0.7464 |
| E3 siatka e3_grid_thr0.8_mh3_ma2 | 846619 → e42ff5 | wysiłek v1 | 0.4627 | 0.4749 |
| E3 siatka e3_grid_thr0.8_mh3_ma3 | 4c00ee → a0c3fd | MOTA | 36.60 % | 41.02 % |
| E3 siatka e3_grid_thr0.8_mh3_ma3 | 4c00ee → a0c3fd | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.8_mh3_ma3 | 4c00ee → a0c3fd | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.8_mh3_ma3 | 4c00ee → a0c3fd | IDS | 57 | 61 |
| E3 siatka e3_grid_thr0.8_mh3_ma3 | 4c00ee → a0c3fd | FN | 12870 | 12390 |
| E3 siatka e3_grid_thr0.8_mh3_ma3 | 4c00ee → a0c3fd | FP | 616 | 144 |
| E3 siatka e3_grid_thr0.8_mh3_ma3 | 4c00ee → a0c3fd | wysiłek v2.1 | 0.7300 | 0.6914 |
| E3 siatka e3_grid_thr0.8_mh3_ma3 | 4c00ee → a0c3fd | wysiłek v2 | 0.7864 | 0.7412 |
| E3 siatka e3_grid_thr0.8_mh3_ma3 | 4c00ee → a0c3fd | wysiłek v1 | 0.4586 | 0.4719 |
| E3 siatka e3_grid_thr0.8_mh3_ma5 | 6dbad3 → 9c05ff | MOTA | 37.15 % | 41.63 % |
| E3 siatka e3_grid_thr0.8_mh3_ma5 | 6dbad3 → 9c05ff | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.8_mh3_ma5 | 6dbad3 → 9c05ff | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.8_mh3_ma5 | 6dbad3 → 9c05ff | IDS | 39 | 42 |
| E3 siatka e3_grid_thr0.8_mh3_ma5 | 6dbad3 → 9c05ff | FN | 12761 | 12275 |
| E3 siatka e3_grid_thr0.8_mh3_ma5 | 6dbad3 → 9c05ff | FP | 625 | 147 |
| E3 siatka e3_grid_thr0.8_mh3_ma5 | 6dbad3 → 9c05ff | wysiłek v2.1 | 0.7233 | 0.6843 |
| E3 siatka e3_grid_thr0.8_mh3_ma5 | 6dbad3 → 9c05ff | wysiłek v2 | 0.7817 | 0.7360 |
| E3 siatka e3_grid_thr0.8_mh3_ma5 | 6dbad3 → 9c05ff | wysiłek v1 | 0.4591 | 0.4719 |
| E3 siatka e3_grid_thr0.8_mh5_ma2 | b08196 → 3448a7 | MOTA | 33.60 % | 37.47 % |
| E3 siatka e3_grid_thr0.8_mh5_ma2 | b08196 → 3448a7 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.8_mh5_ma2 | b08196 → 3448a7 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.8_mh5_ma2 | b08196 → 3448a7 | IDS | 56 | 60 |
| E3 siatka e3_grid_thr0.8_mh5_ma2 | b08196 → 3448a7 | FN | 13619 | 13197 |
| E3 siatka e3_grid_thr0.8_mh5_ma2 | b08196 → 3448a7 | FP | 508 | 94 |
| E3 siatka e3_grid_thr0.8_mh5_ma2 | b08196 → 3448a7 | wysiłek v2.1 | 0.7458 | 0.7104 |
| E3 siatka e3_grid_thr0.8_mh5_ma2 | b08196 → 3448a7 | wysiłek v2 | 0.7948 | 0.7528 |
| E3 siatka e3_grid_thr0.8_mh5_ma2 | b08196 → 3448a7 | wysiłek v1 | 0.4346 | 0.4492 |
| E3 siatka e3_grid_thr0.8_mh5_ma3 | 0d0623 → e30d0b | MOTA | 34.23 % | 38.17 % |
| E3 siatka e3_grid_thr0.8_mh5_ma3 | 0d0623 → e30d0b | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.8_mh5_ma3 | 0d0623 → e30d0b | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.8_mh5_ma3 | 0d0623 → e30d0b | IDS | 39 | 42 |
| E3 siatka e3_grid_thr0.8_mh5_ma3 | 0d0623 → e30d0b | FN | 13493 | 13064 |
| E3 siatka e3_grid_thr0.8_mh5_ma3 | 0d0623 → e30d0b | FP | 518 | 97 |
| E3 siatka e3_grid_thr0.8_mh5_ma3 | 0d0623 → e30d0b | wysiłek v2.1 | 0.7396 | 0.7040 |
| E3 siatka e3_grid_thr0.8_mh5_ma3 | 0d0623 → e30d0b | wysiłek v2 | 0.7897 | 0.7476 |
| E3 siatka e3_grid_thr0.8_mh5_ma3 | 0d0623 → e30d0b | wysiłek v1 | 0.4450 | 0.4592 |
| E3 siatka e3_grid_thr0.8_mh5_ma5 | 819e75 → 7d4a00 | MOTA | 34.83 % | 38.85 % |
| E3 siatka e3_grid_thr0.8_mh5_ma5 | 819e75 → 7d4a00 | Car AP40 | 50.12 % | 61.83 % |
| E3 siatka e3_grid_thr0.8_mh5_ma5 | 819e75 → 7d4a00 | mAP40 | 42.03 % | 46.50 % |
| E3 siatka e3_grid_thr0.8_mh5_ma5 | 819e75 → 7d4a00 | IDS | 30 | 32 |
| E3 siatka e3_grid_thr0.8_mh5_ma5 | 819e75 → 7d4a00 | FN | 13360 | 12924 |
| E3 siatka e3_grid_thr0.8_mh5_ma5 | 819e75 → 7d4a00 | FP | 530 | 102 |
| E3 siatka e3_grid_thr0.8_mh5_ma5 | 819e75 → 7d4a00 | wysiłek v2.1 | 0.7329 | 0.6966 |
| E3 siatka e3_grid_thr0.8_mh5_ma5 | 819e75 → 7d4a00 | wysiłek v2 | 0.7854 | 0.7424 |
| E3 siatka e3_grid_thr0.8_mh5_ma5 | 819e75 → 7d4a00 | wysiłek v1 | 0.4645 | 0.4802 |
| E3 siatka: wybór | f47803 → 4debfa | MOTA wybranej | 50.77 % | 57.07 % |
| E3 siatka: wybór | f47803 → 4debfa | wysiłek v2.1 wybranej | 0.7028 | 0.6599 |
| E4 threshold_sweep_clean_666 | ef155c → ec925a | MOTA wyrocznia | 49.94 % | 56.42 % |
| E4 threshold_sweep_clean_666 | ef155c → ec925a | wysiłek v2.1 wyrocznia | 0.6653 | 0.6231 |
| E4 threshold_sweep_pv_rcnn | c9ec10 → cee517 | MOTA wyrocznia | 53.16 % | 60.49 % |
| E4 threshold_sweep_pv_rcnn | c9ec10 → cee517 | wysiłek v2.1 wyrocznia | 0.6041 | 0.5614 |
| E4 threshold_sweep_second | e82b61 → cc8f0e | MOTA wyrocznia | 55.20 % | 61.91 % |
| E4 threshold_sweep_second | e82b61 → cc8f0e | wysiłek v2.1 wyrocznia | 0.6317 | 0.5868 |
| E4 threshold_sweep_second | e82b61 → cc8f0e | próg wyroczni MOTA Car | 0.5000 | 0.4000 |
| E4 threshold_sweep_second | e82b61 → cc8f0e | próg wyroczni wysiłku Car | 0.8000 | 0.7000 |
| E4 threshold_sweep_voxel_rcnn_car | 7127e9 → 2bd351 | MOTA wyrocznia | 39.03 % | 46.12 % |
| E4 threshold_sweep_voxel_rcnn_car | 7127e9 → 2bd351 | wysiłek v2.1 wyrocznia | 0.7091 | 0.6652 |
| E4 threshold_sweep_zoo | 402086 → 6d0793 | MOTA wyrocznia | 54.44 % | 60.99 % |
| E4 threshold_sweep_zoo | 402086 → 6d0793 | wysiłek v2.1 wyrocznia | 0.6353 | 0.5924 |
| E4 tracking_clean_666 | 1b7c09 → 64699f | MOTA | 49.94 % | 56.42 % |
| E4 tracking_clean_666 | 1b7c09 → 64699f | Car AP40 | 52.84 % | 65.86 % |
| E4 tracking_clean_666 | 1b7c09 → 64699f | mAP40 | 45.95 % | 50.59 % |
| E4 tracking_clean_666 | 1b7c09 → 64699f | IDS | 95 | 97 |
| E4 tracking_clean_666 | 1b7c09 → 64699f | FN | 7216 | 6500 |
| E4 tracking_clean_666 | 1b7c09 → 64699f | FP | 3759 | 3038 |
| E4 tracking_clean_666 | 1b7c09 → 64699f | MOTA Car | 58.31 % | 68.32 % |
| E4 tracking_pv_rcnn | bf3bf2 → 34529a | MOTA | 43.50 % | 50.96 % |
| E4 tracking_pv_rcnn | bf3bf2 → 34529a | Car AP40 | 57.72 % | 71.73 % |
| E4 tracking_pv_rcnn | bf3bf2 → 34529a | mAP40 | 52.77 % | 57.75 % |
| E4 tracking_pv_rcnn | bf3bf2 → 34529a | IDS | 52 | 54 |
| E4 tracking_pv_rcnn | bf3bf2 → 34529a | FN | 4443 | 3624 |
| E4 tracking_pv_rcnn | bf3bf2 → 34529a | FP | 8000 | 7163 |
| E4 tracking_pv_rcnn | bf3bf2 → 34529a | MOTA Car | 55.70 % | 67.18 % |
| E4 tracking_second | 16891c → 9e2516 | MOTA | 55.20 % | 61.91 % |
| E4 tracking_second | 16891c → 9e2516 | Car AP40 | 55.12 % | 69.02 % |
| E4 tracking_second | 16891c → 9e2516 | mAP40 | 49.97 % | 54.93 % |
| E4 tracking_second | 16891c → 9e2516 | IDS | 114 | 115 |
| E4 tracking_second | 16891c → 9e2516 | FN | 7211 | 6472 |
| E4 tracking_second | 16891c → 9e2516 | FP | 2582 | 1834 |
| E4 tracking_second | 16891c → 9e2516 | MOTA Car | 60.26 % | 70.66 % |
| E4 tracking_voxel_rcnn_car | 26fd9e → adda6d | MOTA | 34.08 % | 41.48 % |
| E4 tracking_voxel_rcnn_car | 26fd9e → adda6d | Car AP40 | 57.92 % | 73.63 % |
| E4 tracking_voxel_rcnn_car | 26fd9e → adda6d | mAP40 | 19.31 % | 24.54 % |
| E4 tracking_voxel_rcnn_car | 26fd9e → adda6d | IDS | 32 | 33 |
| E4 tracking_voxel_rcnn_car | 26fd9e → adda6d | FN | 10738 | 9926 |
| E4 tracking_voxel_rcnn_car | 26fd9e → adda6d | FP | 3808 | 2977 |
| E4 tracking_voxel_rcnn_car | 26fd9e → adda6d | MOTA Car | 53.36 % | 64.96 % |
| E4 tracking_zoo | 1f58a9 → d3bf38 | MOTA | 54.44 % | 60.99 % |
| E4 tracking_zoo | 1f58a9 → d3bf38 | Car AP40 | 52.74 % | 65.91 % |
| E4 tracking_zoo | 1f58a9 → d3bf38 | mAP40 | 49.81 % | 54.43 % |
| E4 tracking_zoo | 1f58a9 → d3bf38 | IDS | 86 | 87 |
| E4 tracking_zoo | 1f58a9 → d3bf38 | FN | 7259 | 6536 |
| E4 tracking_zoo | 1f58a9 → d3bf38 | FP | 2730 | 2000 |
| E4 tracking_zoo | 1f58a9 → d3bf38 | MOTA Car | 59.51 % | 69.64 % |
| E8 etap 1 (dev) | 65ff48 → 0b3c24 | a, none: wysiłek v2.1 | 0.7028 | 0.6599 |
| E8 etap 1 (dev) | 65ff48 → 0b3c24 | a, none: MOTA | 50.77 % | 57.07 % |
| E8 etap 1 (dev) | 65ff48 → 0b3c24 | a, rts: wysiłek v2.1 | 0.6915 | 0.6477 |
| E8 etap 1 (dev) | 65ff48 → 0b3c24 | a, rts: MOTA | 51.20 % | 57.48 % |
| E8 etap 1 (dev) | 65ff48 → 0b3c24 | a, median_size: wysiłek v2.1 | 0.6895 | 0.6451 |
| E8 etap 1 (dev) | 65ff48 → 0b3c24 | a, median_size: MOTA | 50.79 % | 57.10 % |
| E8 etap 1 (dev) | 65ff48 → 0b3c24 | a, rts_median_size: wysiłek v2.1 | 0.6811 | 0.6359 |
| E8 etap 1 (dev) | 65ff48 → 0b3c24 | a, rts_median_size: MOTA | 51.21 % | 57.51 % |
| E10 dev | fabc4f → b8b710 | A_s0.4: pokrycie pominiętych | 30.04 % | 33.41 % |
| E10 dev | fabc4f → b8b710 | pominięte w polu widzenia | 8629 | 7944 |
| E10 dev | fabc4f → b8b710 | pominięte (FN) | 8835 | 8156 |

## Stara → nowa: wszystkie zmienione komórki tabel `tables/`

### `tables/e0_leakage_gap.tex` (6 komórek)

| wiersz | kolumna | stara | nowa |
|---|---|---|---|
| 7 czystych sekwencji | clean | 52{,}84 | 65{,}86 |
| 7 czystych sekwencji | full | 52{,}73 | 65{,}71 |
| 7 czystych sekwencji | full − clean [p.p.] | -0{,}10 | -0{,}15 |
| 7 czystych sekwencji | clean | 49{,}24 | 50{,}14 |
| 7 czystych sekwencji | full | 52{,}62 | 53{,}27 |
| 7 czystych sekwencji | full − clean [p.p.] | 3{,}37 | 3{,}13 |

### `tables/e1_clean7_reference.tex` (30 komórek)

| wiersz | kolumna | stara | nowa |
|---|---|---|---|
| PointPillars clean (seed 666) | MOTA [\%] | 49{,}95 | 56{,}43 |
| PointPillars clean (seed 666) | MOTP (IoU) | 0{,}71 | 0{,}73 |
| PointPillars clean (seed 666) | IDS | 95 | 97 |
| PointPillars clean (seed 666) | FRAG | 737 | 749 |
| PointPillars clean (seed 666) | MT | 168 | 186 |
| PointPillars clean (seed 666) | ML | 79 | 60 |
| PointPillars clean (seed 666) | Precyzja [\%] | 79{,}86 | 83{,}71 |
| PointPillars clean (seed 666) | Czułość [\%] | 67{,}38 | 70{,}61 |
| PointPillars clean (seed 666) | AP$_{40}$ Car | 52{,}84 | 65{,}86 |
| PointPillars clean (seed 666) | AP$_{40}$ Ped | 49{,}24 | 50{,}14 |
| PointPillars full (seed 666) | MOTA [\%] | 52{,}51 | 58{,}96 |
| PointPillars full (seed 666) | MOTP (IoU) | 0{,}72 | 0{,}73 |
| PointPillars full (seed 666) | IDS | 88 | 91 |
| PointPillars full (seed 666) | FRAG | 680 | 695 |
| PointPillars full (seed 666) | MT | 167 | 188 |
| PointPillars full (seed 666) | ML | 73 | 55 |
| PointPillars full (seed 666) | Precyzja [\%] | 81{,}55 | 85{,}42 |
| PointPillars full (seed 666) | Czułość [\%] | 68{,}37 | 71{,}59 |
| PointPillars full (seed 666) | AP$_{40}$ Car | 52{,}73 | 65{,}71 |
| PointPillars full (seed 666) | AP$_{40}$ Ped | 52{,}62 | 53{,}28 |
| PointPillars zoo | MOTA [\%] | 54{,}44 | 60{,}99 |
| PointPillars zoo | MOTP (IoU) | 0{,}72 | 0{,}73 |
| PointPillars zoo | IDS | 86 | 87 |
| PointPillars zoo | FRAG | 637 | 657 |
| PointPillars zoo | MT | 159 | 181 |
| PointPillars zoo | ML | 70 | 51 |
| PointPillars zoo | Precyzja [\%] | 84{,}47 | 88{,}61 |
| PointPillars zoo | Czułość [\%] | 67{,}18 | 70{,}43 |
| PointPillars zoo | AP$_{40}$ Car | 52{,}74 | 65{,}91 |
| PointPillars zoo | AP$_{40}$ Ped | 54{,}73 | 55{,}42 |

### `tables/e1_dev_clear_mot.tex` (20 komórek)

| wiersz | kolumna | stara | nowa |
|---|---|---|---|
| PointPillars clean (seed 666) | MOTA [\%] | 51{,}52 | 58{,}23 |
| PointPillars clean (seed 666) | MOTP (IoU) | 0{,}73 | 0{,}75 |
| PointPillars clean (seed 666) | IDS | 78 | 80 |
| PointPillars clean (seed 666) | FRAG | 567 | 579 |
| PointPillars clean (seed 666) | MT | 166 | 184 |
| PointPillars clean (seed 666) | ML | 114 | 95 |
| PointPillars clean (seed 666) | Precyzja [\%] | 84{,}47 | 88{,}95 |
| PointPillars clean (seed 666) | Czułość [\%] | 63{,}57 | 66{,}91 |
| PointPillars clean (seed 666) | AP$_{40}$ Car | 50{,}12 | 61{,}83 |
| PointPillars clean (seed 666) | AP$_{40}$ Ped | 37{,}49 | 39{,}17 |
| PointPillars clean (seed 1) | MOTA [\%] | 51{,}99 | 58{,}74 |
| PointPillars clean (seed 1) | MOTP (IoU) | 0{,}73 | 0{,}74 |
| PointPillars clean (seed 1) | IDS | 65 | 68 |
| PointPillars clean (seed 1) | FRAG | 619 | 643 |
| PointPillars clean (seed 1) | MT | 159 | 180 |
| PointPillars clean (seed 1) | ML | 108 | 89 |
| PointPillars clean (seed 1) | Precyzja [\%] | 84{,}06 | 88{,}49 |
| PointPillars clean (seed 1) | Czułość [\%] | 64{,}52 | 67{,}88 |
| PointPillars clean (seed 1) | AP$_{40}$ Car | 49{,}55 | 60{,}32 |
| PointPillars clean (seed 1) | AP$_{40}$ Ped | 37{,}48 | 39{,}10 |

### `tables/e1_dev_per_sequence.tex` (7 komórek)

| wiersz | kolumna | stara | nowa |
|---|---|---|---|
| 0001 | Obiekty GT | 2793 | 2785 |
| 0001 | MOTA [\%] | 13{,}07 | 64{,}34 |
| 0001 | IDS | 3 | 5 |
| 0001 | FRAG | 25 | 37 |
| 0001 | MT | 36 | 54 |
| 0001 | ML | 33 | 14 |
| 0001 | AP$_{40}$ Car | 16{,}87 | 71{,}72 |

### `tables/e2_effort_models.tex` (66 komórek)

| wiersz | kolumna | stara | nowa |
|---|---|---|---|
| default | MOTA [\%] | 51{,}52 | 58{,}23 |
| default | IDS | 78 | 80 |
| default | v2 | 0{,}86 | 0{,}81 |
| default | v2.1 | 0{,}73 | 0{,}69 |
| default | reject\_track | 100 | 95 |
| min\_hits=1 | MOTA [\%] | 43{,}58 | 50{,}85 |
| min\_hits=1 | IDS | 792 | 841 |
| min\_hits=1 | v1 | 0{,}53 | 0{,}52 |
| min\_hits=1 | v2 | 1{,}27 | 1{,}21 |
| min\_hits=1 | v2.1 | 1{,}09 | 1{,}05 |
| min\_hits=1 | reject\_track | 267 | 265 |
| min\_hits=2 | MOTA [\%] | 51{,}18 | 58{,}08 |
| min\_hits=2 | IDS | 127 | 131 |
| min\_hits=2 | v2 | 0{,}89 | 0{,}84 |
| min\_hits=2 | v2.1 | 0{,}75 | 0{,}71 |
| min\_hits=2 | reject\_track | 124 | 119 |
| min\_hits=5 | MOTA [\%] | 51{,}11 | 57{,}38 |
| min\_hits=5 | IDS | 54 | 56 |
| min\_hits=5 | v2 | 0{,}83 | 0{,}78 |
| min\_hits=5 | v2.1 | 0{,}72 | 0{,}67 |
| min\_hits=5 | reject\_track | 87 | 81 |
| max\_age=1 | MOTA [\%] | 51{,}29 | 57{,}87 |
| max\_age=1 | IDS | 134 | 138 |
| max\_age=1 | v2 | 0{,}86 | 0{,}81 |
| max\_age=1 | v2.1 | 0{,}74 | 0{,}70 |
| max\_age=1 | reject\_track | 118 | 114 |
| max\_age=2 | MOTA [\%] | 51{,}42 | 58{,}11 |
| max\_age=2 | IDS | 97 | 99 |
| max\_age=2 | v1 | 0{,}41 | 0{,}40 |
| max\_age=2 | v2 | 0{,}85 | 0{,}80 |
| max\_age=2 | v2.1 | 0{,}73 | 0{,}69 |
| max\_age=2 | reject\_track | 102 | 98 |
| max\_age=5 | MOTA [\%] | 51{,}57 | 58{,}28 |
| max\_age=5 | IDS | 54 | 55 |
| max\_age=5 | v2 | 0{,}85 | 0{,}80 |
| max\_age=5 | v2.1 | 0{,}73 | 0{,}68 |
| max\_age=5 | reject\_track | 94 | 89 |
| iou\_threshold=0.01 | MOTA [\%] | 51{,}92 | 58{,}87 |
| iou\_threshold=0.01 | IDS | 88 | 89 |
| iou\_threshold=0.01 | v2 | 0{,}87 | 0{,}82 |
| iou\_threshold=0.01 | v2.1 | 0{,}73 | 0{,}69 |
| iou\_threshold=0.01 | reject\_track | 105 | 100 |
| iou\_threshold=0.25 | MOTA [\%] | 49{,}61 | 55{,}81 |
| iou\_threshold=0.25 | IDS | 120 | 121 |
| iou\_threshold=0.25 | v2 | 0{,}85 | 0{,}80 |
| iou\_threshold=0.25 | v2.1 | 0{,}73 | 0{,}69 |
| iou\_threshold=0.25 | reject\_track | 90 | 85 |
| association=bev\_iou | MOTA [\%] | 51{,}60 | 58{,}31 |
| association=bev\_iou | IDS | 77 | 79 |
| association=bev\_iou | v2 | 0{,}86 | 0{,}81 |
| association=bev\_iou | v2.1 | 0{,}73 | 0{,}69 |
| association=bev\_iou | reject\_track | 99 | 94 |
| association=center\_distance | MOTA [\%] | 49{,}49 | 56{,}64 |
| association=center\_distance | v2 | 0{,}86 | 0{,}81 |
| association=center\_distance | v2.1 | 0{,}73 | 0{,}69 |
| association=center\_distance | reject\_track | 94 | 89 |
| size\_ema=False | MOTA [\%] | 51{,}46 | 58{,}15 |
| size\_ema=False | IDS | 77 | 79 |
| size\_ema=False | v2 | 0{,}88 | 0{,}83 |
| size\_ema=False | v2.1 | 0{,}74 | 0{,}70 |
| size\_ema=False | reject\_track | 104 | 99 |
| motion\_model=static | MOTA [\%] | 39{,}16 | 43{,}77 |
| motion\_model=static | IDS | 612 | 686 |
| motion\_model=static | v1 | 0{,}68 | 0{,}70 |
| motion\_model=static | v2 | 1{,}54 | 1{,}55 |
| motion\_model=static | reject\_track | 301 | 317 |

### `tables/e3_effort_sensitivity.tex` (21 komórek)

| wiersz | kolumna | stara | nowa |
|---|---|---|---|
| v1 | Mianownik | 21361 | 21353 |
| v1 | Mianownik | 21361 | 21353 |
| v1 | Mianownik | 21361 | 21353 |
| v1 | Stosunek | 0{,}44 | 0{,}46 |
| v1 | Mianownik | 21361 | 21353 |
| v2 | Stosunek | 0{,}65 | 0{,}56 |
| v2 | Mianownik | 5907 | 5905 |
| v2 | Stosunek | 0{,}85 | 0{,}76 |
| v2 | Mianownik | 5945 | 5943 |
| v2 | Stosunek | 1{,}43 | 1{,}37 |
| v2 | Mianownik | 6071 | 6069 |
| v2 | Stosunek | 1{,}35 | 1{,}32 |
| v2 | Mianownik | 6071 | 6069 |
| v2.1 | Stosunek | 0{,}59 | 0{,}54 |
| v2.1 | Mianownik | 5907 | 5905 |
| v2.1 | Stosunek | 0{,}71 | 0{,}67 |
| v2.1 | Mianownik | 5945 | 5943 |
| v2.1 | Stosunek | 0{,}97 | 0{,}94 |
| v2.1 | Mianownik | 6071 | 6069 |
| v2.1 | Stosunek | 0{,}95 | 0{,}93 |
| v2.1 | Mianownik | 6071 | 6069 |

### `tables/e3_joint_grid.tex` (204 komórek)

| wiersz | kolumna | stara | nowa |
|---|---|---|---|
| 0{,}50 | MOTA [\%] | 51{,}42 | 58{,}11 |
| 0{,}50 | IDS | 97 | 99 |
| 0{,}50 | v1 | 0{,}41 | 0{,}40 |
| 0{,}50 | v2 | 0{,}85 | 0{,}80 |
| 0{,}50 | v2.1 | 0{,}73 | 0{,}69 |
| 0{,}50 | reject | 102 | 98 |
| 0{,}50 | klucze | 3099 | 2819 |
| 0{,}50 | poprawki | 864 | 919 |
| 0{,}50 | usunięcia | 244 | 214 |
| 0{,}50 | MOTA [\%] | 51{,}52 | 58{,}23 |
| 0{,}50 | IDS | 78 | 80 |
| 0{,}50 | v2 | 0{,}86 | 0{,}81 |
| 0{,}50 | v2.1 | 0{,}73 | 0{,}69 |
| 0{,}50 | reject | 100 | 95 |
| 0{,}50 | klucze | 3092 | 2802 |
| 0{,}50 | poprawki | 872 | 937 |
| 0{,}50 | usunięcia | 239 | 210 |
| 0{,}50 | MOTA [\%] | 51{,}57 | 58{,}28 |
| 0{,}50 | IDS | 54 | 55 |
| 0{,}50 | v2 | 0{,}85 | 0{,}80 |
| 0{,}50 | v2.1 | 0{,}73 | 0{,}68 |
| 0{,}50 | reject | 94 | 89 |
| 0{,}50 | klucze | 3086 | 2796 |
| 0{,}50 | poprawki | 903 | 968 |
| 0{,}50 | usunięcia | 220 | 192 |
| 0{,}50 | MOTA [\%] | 50{,}87 | 57{,}12 |
| 0{,}50 | IDS | 69 | 72 |
| 0{,}50 | v2 | 0{,}83 | 0{,}78 |
| 0{,}50 | v2.1 | 0{,}72 | 0{,}68 |
| 0{,}50 | reject | 89 | 84 |
| 0{,}50 | klucze | 3235 | 2972 |
| 0{,}50 | poprawki | 759 | 798 |
| 0{,}50 | usunięcia | 170 | 140 |
| 0{,}50 | MOTA [\%] | 51{,}11 | 57{,}38 |
| 0{,}50 | IDS | 54 | 56 |
| 0{,}50 | v2 | 0{,}83 | 0{,}78 |
| 0{,}50 | v2.1 | 0{,}72 | 0{,}67 |
| 0{,}50 | reject | 87 | 81 |
| 0{,}50 | klucze | 3226 | 2953 |
| 0{,}50 | poprawki | 769 | 818 |
| 0{,}50 | usunięcia | 168 | 139 |
| 0{,}50 | MOTA [\%] | 51{,}26 | 57{,}56 |
| 0{,}50 | IDS | 38 | 39 |
| 0{,}50 | v2 | 0{,}83 | 0{,}78 |
| 0{,}50 | v2.1 | 0{,}72 | 0{,}68 |
| 0{,}50 | reject | 84 | 79 |
| 0{,}50 | klucze | 3201 | 2928 |
| 0{,}50 | poprawki | 814 | 863 |
| 0{,}50 | usunięcia | 164 | 136 |
| 0{,}60 | MOTA [\%] | 50{,}37 | 56{,}62 |
| 0{,}60 | IDS | 81 | 86 |
| 0{,}60 | v2 | 0{,}81 | 0{,}76 |
| 0{,}60 | v2.1 | 0{,}71 | 0{,}66 |
| 0{,}60 | reject | 88 | 85 |
| 0{,}60 | klucze | 3208 | 2945 |
| 0{,}60 | poprawki | 715 | 753 |
| 0{,}60 | usunięcia | 157 | 125 |
| 0{,}60 | MOTA [\%] | 50{,}61 | 56{,}88 |
| 0{,}60 | IDS | 64 | 68 |
| 0{,}60 | v2 | 0{,}81 | 0{,}76 |
| 0{,}60 | v2.1 | 0{,}71 | 0{,}66 |
| 0{,}60 | reject | 81 | 78 |
| 0{,}60 | klucze | 3175 | 2911 |
| 0{,}60 | poprawki | 767 | 805 |
| 0{,}60 | usunięcia | 147 | 116 |
| 0{,}60 | MOTA [\%] | 50{,}77 | 57{,}07 |
| 0{,}60 | IDS | 43 | 46 |
| 0{,}60 | v2 | 0{,}81 | 0{,}76 |
| 0{,}60 | v2.1 | 0{,}70 | 0{,}66 |
| 0{,}60 | reject | 77 | 74 |
| 0{,}60 | klucze | 3177 | 2912 |
| 0{,}60 | poprawki | 776 | 816 |
| 0{,}60 | usunięcia | 133 | 103 |
| 0{,}60 | MOTA [\%] | 49{,}01 | 54{,}79 |
| 0{,}60 | IDS | 63 | 67 |
| 0{,}60 | v2 | 0{,}79 | 0{,}74 |
| 0{,}60 | v2.1 | 0{,}70 | 0{,}66 |
| 0{,}60 | reject | 67 | 62 |
| 0{,}60 | klucze | 3309 | 3052 |
| 0{,}60 | poprawki | 662 | 697 |
| 0{,}60 | usunięcia | 98 | 66 |
| 0{,}60 | MOTA [\%] | 49{,}48 | 55{,}30 |
| 0{,}60 | IDS | 44 | 47 |
| 0{,}60 | v2 | 0{,}79 | 0{,}74 |
| 0{,}60 | v2.1 | 0{,}70 | 0{,}66 |
| 0{,}60 | reject | 61 | 56 |
| 0{,}60 | klucze | 3272 | 3014 |
| 0{,}60 | poprawki | 715 | 750 |
| 0{,}60 | usunięcia | 97 | 66 |
| 0{,}60 | MOTA [\%] | 49{,}76 | 55{,}64 |
| 0{,}60 | IDS | 28 | 30 |
| 0{,}60 | v1 | 0{,}41 | 0{,}42 |
| 0{,}60 | v2 | 0{,}79 | 0{,}74 |
| 0{,}60 | v2.1 | 0{,}70 | 0{,}66 |
| 0{,}60 | reject | 59 | 55 |
| 0{,}60 | klucze | 3261 | 3003 |
| 0{,}60 | poprawki | 727 | 762 |
| 0{,}60 | usunięcia | 99 | 69 |
| 0{,}70 | MOTA [\%] | 45{,}50 | 51{,}10 |
| 0{,}70 | IDS | 105 | 110 |
| 0{,}70 | v2 | 0{,}79 | 0{,}74 |
| 0{,}70 | v2.1 | 0{,}70 | 0{,}66 |
| 0{,}70 | reject | 69 | 65 |
| 0{,}70 | klucze | 3412 | 3167 |
| 0{,}70 | poprawki | 547 | 570 |
| 0{,}70 | usunięcia | 84 | 52 |
| 0{,}70 | MOTA [\%] | 46{,}12 | 51{,}73 |
| 0{,}70 | IDS | 75 | 79 |
| 0{,}70 | v1 | 0{,}43 | 0{,}44 |
| 0{,}70 | v2 | 0{,}79 | 0{,}74 |
| 0{,}70 | v2.1 | 0{,}70 | 0{,}66 |
| 0{,}70 | reject | 66 | 62 |
| 0{,}70 | klucze | 3377 | 3129 |
| 0{,}70 | poprawki | 589 | 612 |
| 0{,}70 | usunięcia | 79 | 49 |
| 0{,}70 | MOTA [\%] | 46{,}70 | 52{,}36 |
| 0{,}70 | IDS | 35 | 38 |
| 0{,}70 | v2 | 0{,}78 | 0{,}73 |
| 0{,}70 | v2.1 | 0{,}70 | 0{,}66 |
| 0{,}70 | reject | 59 | 55 |
| 0{,}70 | klucze | 3348 | 3099 |
| 0{,}70 | poprawki | 649 | 672 |
| 0{,}70 | usunięcia | 77 | 48 |
| 0{,}70 | MOTA [\%] | 43{,}10 | 48{,}22 |
| 0{,}70 | IDS | 77 | 82 |
| 0{,}70 | v1 | 0{,}43 | 0{,}44 |
| 0{,}70 | v2 | 0{,}79 | 0{,}74 |
| 0{,}70 | v2.1 | 0{,}71 | 0{,}67 |
| 0{,}70 | reject | 51 | 48 |
| 0{,}70 | klucze | 3593 | 3358 |
| 0{,}70 | poprawki | 462 | 477 |
| 0{,}70 | usunięcia | 72 | 40 |
| 0{,}70 |  | w tolerancji |  |
| 0{,}70 | MOTA [\%] | 43{,}94 | 49{,}10 |
| 0{,}70 | IDS | 52 | 56 |
| 0{,}70 | v1 | 0{,}42 | 0{,}43 |
| 0{,}70 | v2 | 0{,}78 | 0{,}73 |
| 0{,}70 | v2.1 | 0{,}71 | 0{,}66 |
| 0{,}70 | reject | 51 | 47 |
| 0{,}70 | klucze | 3543 | 3305 |
| 0{,}70 | poprawki | 494 | 511 |
| 0{,}70 | usunięcia | 70 | 39 |
| 0{,}70 | MOTA [\%] | 44{,}81 | 50{,}04 |
| 0{,}70 | IDS | 27 | 30 |
| 0{,}70 | v2 | 0{,}78 | 0{,}73 |
| 0{,}70 | v2.1 | 0{,}70 | 0{,}66 |
| 0{,}70 | reject | 49 | 45 |
| 0{,}70 | klucze | 3484 | 3245 |
| 0{,}70 | poprawki | 555 | 572 |
| 0{,}70 | usunięcia | 68 | 38 |
| 0{,}80 | MOTA [\%] | 36{,}15 | 40{,}50 |
| 0{,}80 | IDS | 77 | 82 |
| 0{,}80 | v1 | 0{,}46 | 0{,}47 |
| 0{,}80 | v2 | 0{,}79 | 0{,}75 |
| 0{,}80 | v2.1 | 0{,}74 | 0{,}70 |
| 0{,}80 | reject | 41 | 38 |
| 0{,}80 | klucze | 3929 | 3723 |
| 0{,}80 | poprawki | 293 | 303 |
| 0{,}80 | usunięcia | 51 | 19 |
| 0{,}80 | MOTA [\%] | 36{,}60 | 41{,}02 |
| 0{,}80 | IDS | 57 | 61 |
| 0{,}80 | v1 | 0{,}46 | 0{,}47 |
| 0{,}80 | v2 | 0{,}79 | 0{,}74 |
| 0{,}80 | v2.1 | 0{,}73 | 0{,}69 |
| 0{,}80 | reject | 38 | 35 |
| 0{,}80 | klucze | 3880 | 3670 |
| 0{,}80 | poprawki | 330 | 341 |
| 0{,}80 | usunięcia | 51 | 19 |
| 0{,}80 | MOTA [\%] | 37{,}15 | 41{,}63 |
| 0{,}80 | IDS | 39 | 42 |
| 0{,}80 | v1 | 0{,}46 | 0{,}47 |
| 0{,}80 | v2 | 0{,}78 | 0{,}74 |
| 0{,}80 | v2.1 | 0{,}72 | 0{,}68 |
| 0{,}80 | reject | 38 | 35 |
| 0{,}80 | klucze | 3843 | 3631 |
| 0{,}80 | poprawki | 349 | 360 |
| 0{,}80 | usunięcia | 48 | 17 |
| 0{,}80 | MOTA [\%] | 33{,}60 | 37{,}47 |
| 0{,}80 | IDS | 56 | 60 |
| 0{,}80 | v1 | 0{,}43 | 0{,}45 |
| 0{,}80 | v2 | 0{,}79 | 0{,}75 |
| 0{,}80 | v2.1 | 0{,}75 | 0{,}71 |
| 0{,}80 | reject | 32 | 29 |
| 0{,}80 | klucze | 4096 | 3910 |
| 0{,}80 | poprawki | 225 | 229 |
| 0{,}80 | usunięcia | 41 | 10 |
| 0{,}80 | MOTA [\%] | 34{,}23 | 38{,}17 |
| 0{,}80 | IDS | 39 | 42 |
| 0{,}80 | v1 | 0{,}44 | 0{,}46 |
| 0{,}80 | v2 | 0{,}79 | 0{,}75 |
| 0{,}80 | v2.1 | 0{,}74 | 0{,}70 |
| 0{,}80 | reject | 31 | 28 |
| 0{,}80 | klucze | 4051 | 3864 |
| 0{,}80 | poprawki | 249 | 253 |
| 0{,}80 | usunięcia | 42 | 12 |
| 0{,}80 | MOTA [\%] | 34{,}83 | 38{,}85 |
| 0{,}80 | IDS | 30 | 32 |
| 0{,}80 | v1 | 0{,}46 | 0{,}48 |
| 0{,}80 | v2 | 0{,}79 | 0{,}74 |
| 0{,}80 | v2.1 | 0{,}73 | 0{,}70 |
| 0{,}80 | reject | 31 | 28 |
| 0{,}80 | klucze | 4003 | 3813 |
| 0{,}80 | poprawki | 266 | 270 |
| 0{,}80 | usunięcia | 41 | 11 |

### `tables/e3_joint_grid_stability.tex` (1 komórek)

| wiersz | kolumna | stara | nowa |
|---|---|---|---|
| tolerancja 0.03 | Wybrana konfiguracja | thr0.5\_mh5\_ma5 | thr0.5\_mh5\_ma3 |

### `tables/e3_threshold_effort_models.tex` (39 komórek)

| wiersz | kolumna | stara | nowa |
|---|---|---|---|
| 0{,}10 | MOTA [\%] | -57{,}69 | -49{,}98 |
| 0{,}10 | IDS | 108 | 112 |
| 0{,}10 | v2 | 1{,}62 | 1{,}58 |
| 0{,}10 | v2.1 | 1{,}44 | 1{,}40 |
| 0{,}20 | MOTA [\%] | 14{,}01 | 21{,}58 |
| 0{,}20 | IDS | 97 | 100 |
| 0{,}20 | v2 | 1{,}15 | 1{,}11 |
| 0{,}20 | v2.1 | 0{,}97 | 0{,}93 |
| 0{,}30 | MOTA [\%] | 37{,}35 | 44{,}76 |
| 0{,}30 | IDS | 82 | 84 |
| 0{,}30 | v2 | 1{,}00 | 0{,}95 |
| 0{,}30 | v2.1 | 0{,}83 | 0{,}79 |
| 0{,}40 | MOTA [\%] | 47{,}19 | 54{,}30 |
| 0{,}40 | IDS | 80 | 83 |
| 0{,}40 | v2 | 0{,}91 | 0{,}86 |
| 0{,}40 | v2.1 | 0{,}77 | 0{,}73 |
| 0{,}50 | MOTA [\%] | 51{,}52 | 58{,}23 |
| 0{,}50 | IDS | 78 | 80 |
| 0{,}50 | v2 | 0{,}86 | 0{,}81 |
| 0{,}50 | v2.1 | 0{,}73 | 0{,}69 |
| 0{,}60 | MOTA [\%] | 50{,}61 | 56{,}88 |
| 0{,}60 | IDS | 64 | 68 |
| 0{,}60 | v2 | 0{,}81 | 0{,}76 |
| 0{,}60 | v2.1 | 0{,}71 | 0{,}66 |
| 0{,}70 | MOTA [\%] | 46{,}12 | 51{,}73 |
| 0{,}70 | IDS | 75 | 79 |
| 0{,}70 | v1 | 0{,}43 | 0{,}44 |
| 0{,}70 | v2 | 0{,}79 | 0{,}74 |
| 0{,}70 | v2.1 | 0{,}70 | 0{,}66 |
| 0{,}80 | MOTA [\%] | 36{,}60 | 41{,}02 |
| 0{,}80 | IDS | 57 | 61 |
| 0{,}80 | v1 | 0{,}46 | 0{,}47 |
| 0{,}80 | v2 | 0{,}79 | 0{,}74 |
| 0{,}80 | v2.1 | 0{,}73 | 0{,}69 |
| 0{,}90 | MOTA [\%] | 24{,}40 | 27{,}18 |
| 0{,}90 | IDS | 47 | 50 |
| 0{,}90 | v1 | 0{,}38 | 0{,}40 |
| 0{,}90 | v2 | 0{,}81 | 0{,}78 |
| 0{,}90 | v2.1 | 0{,}79 | 0{,}76 |

### `tables/e4_clean7_tracking.tex` (40 komórek)

| wiersz | kolumna | stara | nowa |
|---|---|---|---|
| PointPillars clean (seed 666) | MOTA [\%] | 49{,}94 | 56{,}42 |
| PointPillars clean (seed 666) | IDS | 95 | 97 |
| PointPillars clean (seed 666) | FP | 3759 | 3038 |
| PointPillars clean (seed 666) | FN | 7216 | 6500 |
| PointPillars clean (seed 666) | v2.1 | 0{,}68 | 0{,}64 |
| PointPillars clean (seed 666) | MOTA Car [\%] | 58{,}31 | 68{,}32 |
| PointPillars clean (seed 666) | IDS Car | 32 | 34 |
| PointPillars clean (seed 666) | v2.1 Car | 0{,}66 | 0{,}59 |
| PointPillars zoo | MOTA [\%] | 54{,}44 | 60{,}99 |
| PointPillars zoo | IDS | 86 | 87 |
| PointPillars zoo | FP | 2730 | 2000 |
| PointPillars zoo | FN | 7259 | 6536 |
| PointPillars zoo | v2.1 | 0{,}65 | 0{,}61 |
| PointPillars zoo | MOTA Car [\%] | 59{,}51 | 69{,}64 |
| PointPillars zoo | IDS Car | 33 | 34 |
| PointPillars zoo | v2.1 Car | 0{,}66 | 0{,}59 |
| SECOND (zoo) | MOTA [\%] | 55{,}20 | 61{,}91 |
| SECOND (zoo) | IDS | 114 | 115 |
| SECOND (zoo) | FP | 2582 | 1834 |
| SECOND (zoo) | FN | 7211 | 6472 |
| SECOND (zoo) | v2.1 | 0{,}64 | 0{,}60 |
| SECOND (zoo) | MOTA Car [\%] | 60{,}26 | 70{,}66 |
| SECOND (zoo) | IDS Car | 37 | 38 |
| SECOND (zoo) | v2.1 Car | 0{,}63 | 0{,}56 |
| PV-RCNN (zoo) | MOTA [\%] | 43{,}50 | 50{,}96 |
| PV-RCNN (zoo) | IDS | 52 | 54 |
| PV-RCNN (zoo) | FP | 8000 | 7163 |
| PV-RCNN (zoo) | FN | 4443 | 3624 |
| PV-RCNN (zoo) | v2.1 | 0{,}65 | 0{,}61 |
| PV-RCNN (zoo) | MOTA Car [\%] | 55{,}70 | 67{,}18 |
| PV-RCNN (zoo) | IDS Car | 21 | 23 |
| PV-RCNN (zoo) | v2.1 Car | 0{,}65 | 0{,}59 |
| Voxel R-CNN Car (zoo) | MOTA [\%] | 34{,}08 | 41{,}48 |
| Voxel R-CNN Car (zoo) | IDS | 32 | 33 |
| Voxel R-CNN Car (zoo) | FP | 3808 | 2977 |
| Voxel R-CNN Car (zoo) | FN | 10738 | 9926 |
| Voxel R-CNN Car (zoo) | v2.1 | 0{,}78 | 0{,}74 |
| Voxel R-CNN Car (zoo) | MOTA Car [\%] | 53{,}36 | 64{,}96 |
| Voxel R-CNN Car (zoo) | IDS Car | 32 | 33 |
| Voxel R-CNN Car (zoo) | v2.1 Car | 0{,}67 | 0{,}61 |

### `tables/e4_threshold_oracle.tex` (22 komórek)

| wiersz | kolumna | stara | nowa |
|---|---|---|---|
| PointPillars clean (seed 666) | MOTA [\%] | 49{,}94 | 56{,}42 |
| PointPillars clean (seed 666) | v2.1 | 0{,}67 | 0{,}62 |
| PointPillars clean (seed 666) | MOTA Car [\%] | 58{,}31 | 68{,}32 |
| PointPillars clean (seed 666) | v2.1 Car | 0{,}63 | 0{,}56 |
| PointPillars zoo | MOTA [\%] | 54{,}44 | 60{,}99 |
| PointPillars zoo | v2.1 | 0{,}64 | 0{,}59 |
| PointPillars zoo | MOTA Car [\%] | 59{,}51 | 69{,}64 |
| PointPillars zoo | v2.1 Car | 0{,}62 | 0{,}55 |
| SECOND (zoo) | MOTA [\%] | 55{,}20 | 61{,}91 |
| SECOND (zoo) | v2.1 | 0{,}63 | 0{,}59 |
| SECOND (zoo) | próg | 0{,}50 | 0{,}40 |
| SECOND (zoo) | MOTA Car [\%] | 60{,}26 | 70{,}73 |
| SECOND (zoo) | próg | 0{,}80 | 0{,}70 |
| SECOND (zoo) | v2.1 Car | 0{,}61 | 0{,}54 |
| PV-RCNN (zoo) | MOTA [\%] | 53{,}16 | 60{,}49 |
| PV-RCNN (zoo) | v2.1 | 0{,}60 | 0{,}56 |
| PV-RCNN (zoo) | MOTA Car [\%] | 60{,}10 | 71{,}12 |
| PV-RCNN (zoo) | v2.1 Car | 0{,}57 | 0{,}50 |
| Voxel R-CNN Car (zoo) | MOTA [\%] | 39{,}03 | 46{,}12 |
| Voxel R-CNN Car (zoo) | v2.1 | 0{,}71 | 0{,}67 |
| Voxel R-CNN Car (zoo) | MOTA Car [\%] | 61{,}10 | 72{,}22 |
| Voxel R-CNN Car (zoo) | v2.1 Car | 0{,}55 | 0{,}49 |

### `tables/seed_spread.tex` (6 komórek)

| wiersz | kolumna | stara | nowa |
|---|---|---|---|
| 7 czystych | Δ Car | -0{,}72 | -0{,}48 |
| 7 czystych | Δ Ped | -0{,}11 | -0{,}23 |
| 7 czystych | Δ MOTA | -0{,}93 | -0{,}89 |
| dev (E1) | Δ Car | -0{,}57 | -1{,}51 |
| dev (E1) | Δ Ped | -0{,}01 | -0{,}07 |
| dev (E1) | Δ MOTA | 0{,}46 | 0{,}51 |
