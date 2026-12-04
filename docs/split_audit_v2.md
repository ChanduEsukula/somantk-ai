# Somantk AI — Split Audit & Migration (`v1` → `v2_untouched_test`)

**Date:** 2026-12-04  
**Pinned Dataset Revision:** `d5b88d3abcf659f304a107f4336b71b4e2159133`  
**Active Manifest:** `manifests/splits_nearmiss_v2_untouched_test.json`

## 1. Audit Finding on `manifests/splits_nearmiss_v1.json`

Auditing the 30 previously inspected Phase 1B–3 pilot/demonstration runs (`nearmiss-artifacts-00001..00010.tar`) against `v1` revealed that **9 previously inspected runs** had been assigned to `test_run_ids`:

1. `00f2bbb80d7badad0134_run_25_seed_750796930` *(Phase 2 demo clip)*
2. `016c1396912bfc432997_run_3_seed_1053328212`
3. `018461e5b5cf7a482d3f_run_7_seed_659607876`
4. `019b03676f77ba21f644_run_5_seed_946900070`
5. `01ce771b887143b4a592_run_13_seed_1930806231`
6. `01d845d245e362161c7e_run_11_seed_2081127967`
7. `04ea23649a6f7cb2eea7_run_27_seed_523198994`
8. `054b0c8fbf9231bb5e64_run_5_seed_1298670252`
9. `05761a14cf211fdb7562_run_21_seed_742094177`

## 2. Corrective Action (`v2_untouched_test`)

Using `build_matched_nested_splits(..., excluded_from_test_run_ids=inspected_30)`:
- All **30 previously inspected runs** are strictly excluded from `test_run_ids` and placed inside development partitions (`full_train` / `val`).
- **`test_run_ids` (328 runs)** is now **100% genuinely untouched**—zero runs inspected during Phases 1B–3.
- **Partition Counts Preserved:** `1,068` full_train / `246` val / `328` untouched test (`1,642` matched runs total).
- **Nested Training Subsets:** `train_18` (18) ⊂ `train_100` (100) ⊂ `train_300` (300) ⊂ `train_500` (500) ⊂ `train_1068` (1,068).
- **Automated Leakage Enforcement:** `assert_split_integrity` verifies zero `run_id` overlap, zero simulation `seed` overlap, zero inspected runs in `test_run_ids`, and strict training subset nesting.
