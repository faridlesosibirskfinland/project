# Независимое ревью SGL-ED

Статус: PASS_COMPONENT_ONLY. Блокирующих расхождений в просмотренном компоненте не обнаружено.

Проверены авторские исходники SGL-Torch на указанном commit, производственный модуль,
контрольный скрипт и журналы. Авторский training loop не выполнялся. Численные
настройки исследования из примеров не переносились. Источник: 
https://github.com/wujcan/SGL-Torch/tree/c56328817daa6ebd7669cb9c0429a1f0f3dad5b9 .

Независимый скалярный оракул подтвердил полный знаменатель InfoNCE, обе ветви
градиента, повторяющиеся якоря, отрицательный внешний множитель и четыре способа
разбиения. Отдельно проверены общие исходные тензоры в ветвях query/key, градиент
невыбранного кандидата и остановка backward. Максимальная абсолютная ошибка
проверенного градиента составила 8.881784197001252e-16.

После основного контроля автор добавил строгую проверку CSR до канонизации.
Прочитан адресный журнал этой проверки и отдельный контроль float32.
Успешные наборы обучения повторно не запускались.

Результат разрешает техническую интеграцию этого компонента. Он не утверждает
приёмку на Windows, научный допуск, полный checkpoint или ограничение RSS операционной системой.

## Привязка доказательств

```json
{
  "status": "PASS_COMPONENT_ONLY",
  "reviewer": "ease_latency_review",
  "source_sha256": {
    "MAG_REAL/scripts/r01_sgl.py": "4cfb1ed626b5e502d1caa4f97716fb9898a0a00134a9fcfac731ea144e2225c5",
    "scripts/check_r01_sgl.py": "b6b23914b19c1eb8b249930175cd3d75504bbd840dc4da89b91625a0f417e103",
    "MAG_REAL/scripts/r01_neural_adapters.py": "fc71a5307beed35620a5a66d27e5aaef1581e84335e2339fcd8e2962ce9f96b0"
  },
  "evidence_sha256": {
    "logs/r01_sgl_adapters_20261228_110012_m38bH1.log": "c3a0c9ee473e9aebc65dbe13c9ffe128fc009a94a26f3211e57c76fb7fe95f9d",
    "logs/r01_sgl_csr_guard_20261228_110052_4clMPx.log": "3ba9b542c5e36b92391a7ca4ed0bde127396ef6835eae5d638f1d837de1ea802",
    "logs/r01_sgl_float32_20261228_110217_06V0tX.log": "00680a693d387b23ed572e0e7fa28228572d0e7a97af576346603b0afa5edff4",
    "logs/sgl_exact_gradient_review_20261228_110020_Bh9OnO.log": "7920d3bf8f8a728fc5783fff2ab77d4893a124019ae0b8b15cd781b6724755d7",
    "logs/sgl_primary_20261228T075506Z_d5f555cf.json": "2859cde13b3bc4f1e7f04a6961571a8ad812b1a5b21f7e9260302e582d53b9f6"
  },
  "independent_probe": "logs/review_sgl_exact_gradient_20261228_c9b46da1.py",
  "independent_probe_sha256": "62cc1af10ae8914b7aa0e38a42b6c412a3ddf4381ab8a9f639746cc82f44bd14",
  "primary_commit": "c56328817daa6ebd7669cb9c0429a1f0f3dad5b9",
  "author_groups": "9 original + 1 float32; CSR affected group separately passed",
  "inspected": [
    "two independent fixed-size ED views per epoch",
    "uniform-user E positive-edge-count samples",
    "original graph BPR SUM and repeated sampled initial-embedding L2",
    "same-type full denominators including cold items",
    "repeated batch anchors are not deduplicated",
    "chunked InfoNCE exact first-order backward"
  ],
  "independent_controls": [
    "scalar full-denominator loss and both gradients",
    "negative upstream multiplier and repeated positive IDs",
    "four chunk layouts",
    "shared leaf accumulates query and key gradients",
    "non-anchor candidates receive denominator gradients",
    "four retained tensors without logits",
    "cooperative backward cancellation"
  ],
  "max_abs_gradient_error": 8.881784197001252e-16,
  "blocking_findings": [],
  "production_changed_by_reviewer": false,
  "environment": {
    "numpy": "2.2.6",
    "scipy": "1.15.3",
    "torch": "2.8.0+cpu",
    "platform": "Linux CPU"
  },
  "limitations": [
    "first-order autograd only",
    "array preflight is not OS RSS enforcement",
    "cancellation is cooperative between CPU kernels",
    "deterministic full-fit restart; no optimizer checkpoint",
    "no native Windows acceptance or scientific qualification",
    "no full data training or student speed measurement"
  ]
}
```
