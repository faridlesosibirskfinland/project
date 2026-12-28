# Независимое ревью IRGAN

Статус: PASS_COMPONENT_ONLY. Один выявленный дефект входной проверки исправлен.
Оставшихся блокирующих замечаний в просмотренном компоненте нет.

Прочитаны первичные исходники автора, их зафиксированные SHA, производственный
адаптер, авторский набор из девяти контрольных групп и независимый скалярный
finite-difference оракул полного малого раунда. Авторское обучение не запускалось.
Дополнительно получен и прочитан utils.py. Он подтверждает удвоение числа
примеров при разворачивании B пар и порядок positive/negative. Исходные файлы
хранятся вне Git; журнал чтения utils.py содержит полученный текст.

Проверены p/q importance correction с остановкой градиента, reward=2sigmoid(D)-1,
полный каталог при выборке D/G, отдельные обновления параметров моделей, SUM
дискриминаторной loss и повторный вклад batch L2. DNS-предобучение фиксирует
выбор отрицательных объектов до начала эпохи и обновляет по одному triple.
Последняя явно заданная эпоха заменяет авторский выбор по test P@5. Адаптер
не принимает test данные и не загружает внешний pickle.

Независимый контрпример обнаружил принятие CSR с column=-1. Torch мог трактовать
такое значение как последний объект. Автор добавил полную проверку структуры
частной CSR до канонизации. Адресный контроль автора проверил -1 и выход за
верхнюю границу до создания модели. Повтор независимого контрпримера прошёл.
Удаление только этого блока из финального текста точно восстанавливает прежний
SHA: математический код после девяти успешных групп не менялся.

Первичные материалы: https://arxiv.org/pdf/1705.10513v2 и
https://github.com/geek-ai/irgan/tree/master/item_recommendation . Точные SHA
прочитанных файлов приведены в связанном авторском source receipt.

Это компонентный результат на Linux CPU, не натурная приёмка Windows.
Полный научный запуск, выбор численных настроек, контроль RSS операционной
системой и checkpoint весов/оптимизатора/RNG этим результатом не заявляются.

## Привязка доказательств

```json
{
  "status": "PASS_COMPONENT_ONLY",
  "reviewer": "ease_latency_review",
  "files": {
    "MAG_REAL/scripts/r01_irgan.py": "d2375d44eb540450026f5da00fe1aa80447dd5e8231edcf1b1928e9d92ad0073",
    "scripts/check_r01_irgan.py": "a139527c84e7f4b30708a4d3be8fe6c62cc34887a8ae8bd517faec1086f75a9c"
  },
  "evidence_sha256": {
    "logs/r01_irgan_contract_20261228T080301Z_51acb773.json": "e08f517e24c097b5dab4d77fd917cbe0948984b469beed89a18642739a8661b4",
    "logs/r01_irgan_controls_20261228_110118_kZFpmN.log": "887cb4ae5c9ab9d47df6c050f9027233b448871b22d3448b4275b33009c77d72",
    "logs/irgan_input_boundary_review_20261228_110558_jCJZ0h.log": "99ad5ecd0dbf8a1f08efd4d6250014d51c48fae6925309ac6b5ab1152b410925",
    "logs/r01_irgan_csr_reviewfix_20261228_110633_1Iu7Bw.log": "cfb4d6011d801647d649ac70e2825d148c8315c4a27b478ee5ab6da9d63cd57a",
    "logs/irgan_input_boundary_review_fixed_20261228_110714_kpaFYV.log": "5743b8439aa37b286ddae112b8787ff8fdb5f3fb276db837c0f13cd3f3a714f3",
    "logs/irgan_batch_primary_20261228T080627Z_4d6e1834.json": "94107be66c4917d96876ae62dc9210042278c92e295ed847bc82ac95c5c73a99",
    "logs/irgan_batch_primary_review_20261228_110622_Z7WwT2.log": "74c5e73dc966da1b5b26a340e5bfc66e7b5f60fe95a5dd410d118d92dcfc4098"
  },
  "exact_delta_previous_source_sha256": "69ab76adfa396699ab07d88803fd8cf07b9110aabb6684e6a97c78d2b03fbb32",
  "source_review": {
    "author_sources": "cf_gan, gen_model, dis_model, cf_dns, dis_model_dns, and independent utils.py read",
    "source_code_executed": false,
    "snapshot_files_outside_git": true,
    "utils_source_read_log_contains_retrieved_text": true,
    "utils_sha256": "9d5e7a813ba3766761915d7853bca2faad0bd808019c2765b27b206d55a2d040",
    "utils_batches": "Each input triple expands to two examples in positive/negative order; d_batch_pairs counts triples"
  },
  "inspected_equations": [
    "Independent MF+bias G and D parameter sets; SGD phase changes only its own model",
    "D full-catalog softmax(G/temperature) samples with replacement, including observed positives and cold columns",
    "D vector TensorFlow objective corresponds to SUM BCE plus example-count times sampled half-square L2; repeated rows count repeatedly",
    "G p=softmax(G); q=(1-alpha)p+alpha uniform-positive; full catalog support",
    "G mean log-p score-function estimator uses detached (2 sigmoid(D)-1)*p/q; gradients cannot flow through D or the importance ratio",
    "G sampled L2 counts the user once and repeated sampled item/bias rows repeatedly",
    "DNS selects the largest score among uniform unobserved candidates at the beginning of each epoch; first candidate wins a tie",
    "One BPR-DNS SGD step per positive triple matches cf_dns.py; no hidden batching change",
    "Fixed explicit pretrain epochs and last-epoch selection replace external pickle and author test-best selection by the approved project contract",
    "Returned scorer uses final G and all input columns; no test-set access in the adapter"
  ],
  "author_controls": "Nine original groups, including scalar finite-difference complete micro-round, read without repeat; one added malformed-CSR group passed",
  "independent_probe": "Negative CSR column was accepted before fix and rejected with IRGAN_MATRIX after fix; no training rerun",
  "finding": {
    "id": "IRGAN_NEGATIVE_CSR_INDEX",
    "state": "CLOSED",
    "before": "Column -1 passed canonicalization and could mean the last Torch item",
    "fix": "Private CSR check_format(full_check=True) before sum_duplicates; typed conversion errors; tests for -1 and upper-bound column before model creation"
  },
  "remaining_blocking_findings": [],
  "production_changed_by_reviewer": false,
  "environment": {
    "numpy": "2.2.6",
    "scipy": "1.15.3",
    "torch": "2.8.0+cpu",
    "platform": "Linux CPU"
  },
  "limits": [
    "No study hyperparameters registered by this component",
    "No scientific qualification or native Windows acceptance",
    "No external primary training run",
    "Cooperative stopping between CPU kernels",
    "Array allocation preflight is not OS RSS enforcement",
    "Full-fit deterministic restart; no optimizer/RNG epoch checkpoint"
  ]
}
```
