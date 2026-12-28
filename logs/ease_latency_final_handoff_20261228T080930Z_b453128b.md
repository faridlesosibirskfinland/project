# Итоговая передача артефактов ease_latency_review

Инвентарь не запускает проверки и не изменяет Git. Точные относительные пути находятся в соседнем TXT; SHA исходников и доказательств — в JSON. В список включены собственные результаты и отдельно обозначенные связанные peer evidence. Кеши зависимостей и внешние исходные snapshot-каталоги исключены.

## Исправление метаданных Two-Tower

Поле `parameters` в записи `080518Z_5270a90e` недействительно: оно содержало имя метода вместо имён 28 обязательных параметров. Эта запись сохранена как историческая и явно заменена записью `080711Z_3af0ea9f`. Код, тесты и их SHA при исправлении метаданных не изменялись. Отрицательный журнал ошибочной проверки количества полей также сохранён.

## code_and_permanent_tests

- `MAG_REAL/scripts/r01_neural_adapters.py`
- `scripts/check_r01_neural_adapters.py`
- `MAG_REAL/scripts/full_study_executor.py`
- `MAG_REAL/scripts/r01_registered_block.py`
- `scripts/check_r01_registered_storage.py`
- `MAG_REAL/scripts/r01_two_tower.py`
- `scripts/check_r01_two_tower.py`

## neural_owned_and_primary_read_controls

- `logs/f04_neural_primary_cache_20261228T072056Z_c80888a2.json`
- `logs/f04_neural_reviews_20261228_103449_v0jHVG.log`
- `logs/f04_neural_runtime_20261228_102056_V5njmk.log`
- `logs/f04_neural_runtime_20261228_4d440559.py`
- `logs/f04_neural_runtime_deps_20261228_102308_mHw4zN.log`
- `logs/f04_neural_runtime_deps_20261228_4d440559.py`
- `logs/f04_neural_sources_20261228_101946_UXqm5b.log`
- `logs/f04_neural_sources_20261228_4d440559.py`
- `logs/r01_neural_adapters_20261228_102920_rKqh87.log`
- `logs/r01_neural_contract_20261228T073449Z_e85da682.json`
- `logs/r01_neural_real_input_20261228_103316_6t7YCo.log`
- `logs/r01_neural_sources_and_remaining_contracts_20261228T073449Z_e85da682.md`
- `logs/write_f04_neural_reviews_20261228_c9b46da1.py`

## graph_independent_review

- `logs/capture_r01_graph_sources_20261228_c9b46da1.py`
- `logs/r01_graph_independent_review_20261228T073449Z_e85da682.json`
- `logs/r01_graph_primary_20261228T073006Z_75943c0e.json`
- `logs/r01_graph_primary_20261228_103006_iryafy.log`
- `logs/r01_graph_review_delta_20261228T073229Z_3106d1ef.json`
- `logs/r01_graph_review_delta_20261228_103229_a8jGGs.log`
- `logs/r01_graph_source_followup_20261228_103043_ob96Uq.log`

## registered_storage_owned_controls

- `logs/r01_registered_commit_source_guard_20261228_104440_5zSMGJ.log`
- `logs/r01_registered_constructor_stop_20261228_104401_q3Azc3.log`
- `logs/r01_registered_existing_interfaces_20261228_104752_q6sBLf.log`
- `logs/r01_registered_result_20261228_105145_jF6kUl.log`
- `logs/r01_registered_review_fix_20261228_104804_sHmSwW.log`
- `logs/r01_registered_storage_20261228_104233_0pa0h3.log`
- `logs/r01_registered_storage_recovery_20261228_104319_zFlEn2.log`
- `logs/r01_registered_storage_result_20261228T075145Z_047db5a0.json`
- `logs/r01_registered_storage_result_20261228T075145Z_047db5a0.md`
- `logs/r01_registered_validation_binding_20261228_104933_Fk9mmF.log`
- `logs/write_r01_registered_result_20261228_c9b46da1.py`

## two_tower_owned_controls_and_receipts

- `logs/r01_two_tower_20261228_105813_WGjneq.log`
- `logs/r01_two_tower_component_20261228T080518Z_5270a90e.json`
- `logs/r01_two_tower_component_20261228T080518Z_5270a90e.md`
- `logs/r01_two_tower_component_20261228T080711Z_3af0ea9f.json`
- `logs/r01_two_tower_component_20261228T080711Z_3af0ea9f.md`
- `logs/r01_two_tower_contract_fields_20261228_110700_dbZFyW.log`
- `logs/r01_two_tower_contract_fields_final_20261228_110711_BC2O6S.log`
- `logs/r01_two_tower_sgl_receipts_20261228_110517_5AsBGS.log`
- `logs/write_two_tower_and_sgl_review_20261228_c9b46da1.py`

## sgl_independent_review

- `logs/r01_sgl_independent_review_20261228T080518Z_771c90e1.json`
- `logs/r01_sgl_independent_review_20261228T080518Z_771c90e1.md`
- `logs/review_sgl_exact_gradient_20261228_c9b46da1.py`
- `logs/sgl_exact_gradient_review_20261228_110020_Bh9OnO.log`

## irgan_independent_review

- `logs/irgan_batch_primary_20261228T080627Z_4d6e1834.json`
- `logs/irgan_batch_primary_review_20261228_110622_Z7WwT2.log`
- `logs/irgan_independent_review_final_20261228_110756_15wSns.log`
- `logs/irgan_input_boundary_review_20261228_110558_jCJZ0h.log`
- `logs/irgan_input_boundary_review_fixed_20261228_110714_kpaFYV.log`
- `logs/r01_irgan_independent_review_20261228T080757Z_d1bd64b0.json`
- `logs/r01_irgan_independent_review_20261228T080757Z_d1bd64b0.md`
- `logs/read_irgan_batch_primary_20261228_c9b46da1.py`
- `logs/review_irgan_input_boundary_20261228_c9b46da1.py`
- `logs/write_irgan_independent_review_20261228_c9b46da1.py`

## related_peer_evidence_not_owned_production

- `logs/r01_neural_delta_independent_review_20261228T073351Z_d7c6ec1b.json`
- `logs/r01_neural_delta_independent_review_20261228T073351Z_d7c6ec1b.md`
- `logs/r01_neural_delta_review_20261228_103351_Ts8gnj.log`
- `logs/r01_neural_independent_review_20261228T073137Z_b6286700.json`
- `logs/r01_neural_independent_review_20261228T073137Z_b6286700.md`
- `logs/r01_neural_independent_review_20261228_102924_Mp7ukh.log`
- `logs/r01_neural_independent_review_20261228_102930_OoReC0.log`
- `logs/r01_neural_review_receipt_20261228_103136_RCAW8o.log`
- `logs/r01_registered_independent_review_20261228T075105Z_5e110d0c.json`
- `logs/r01_registered_independent_review_20261228T075105Z_5e110d0c.md`
- `logs/r01_registered_independent_review_20261228_105105_lHRTZX.log`
- `logs/r01_registered_input_binding_review_20261228_104630_uCO3ij.log`
- `logs/r01_registered_validation_method_review_20261228_104907_Vr23Fn.log`
- `logs/r01_two_tower_independent_review_20261228T080359Z_0c4159c4.json`
- `logs/r01_two_tower_independent_review_20261228T080359Z_0c4159c4.md`
- `logs/review_r01_neural_20261228_c9b46da1.py`
- `logs/review_registered_input_binding_20261228_c9b46da1.py`
- `logs/review_registered_validation_methods_20261228_c9b46da1.py`
- `logs/review_two_tower_boundary_20261228_c9b46da1.py`
- `logs/two_tower_boundary_review_20261228_110217_c0kqC3.log`
- `logs/write_sgl_and_two_tower_reviews_20261228_c9b46da1.py`

## handoff_writer_and_log

- `logs/ease_latency_final_handoff_20261228_110930_FkFUl5.log`
- `logs/write_ease_latency_final_handoff_20261228_c9b46da1.py`

