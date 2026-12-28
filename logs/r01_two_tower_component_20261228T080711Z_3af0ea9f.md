# Two-Tower: реализованный контракт

Реализован явно согласованный вариант: две нелинейные MLP над ID пользователя и
объекта, L2-нормирование, cosine score и pairwise BPR. Обе башни содержат минимум
один скрытый нелинейный слой. Первый affine над one-hot ID вычисляется точным
lookup; плотная one-hot матрица не создаётся. Все численные настройки обязательны.

Функция потерь — среднее softplus отрицательного BPR margin плюс половина
явного коэффициента L2, умноженная на сумму квадратов всех параметров. В неё входят
также bias и невыбранные строки. Знаменатель нормирования — max(norm, epsilon).
Последний важен для нулевых и малых векторов и не является скрытым параметром.

Источник семейства BPR: https://arxiv.org/abs/1205.2618 . Архитектурная справка
двух башен: https://www.tensorflow.org/recommenders/examples/basic_retrieval .
Данный сочетанный вариант утверждён для проекта; он не выдаётся за тождественную
реализацию loss из примера TensorFlow Recommenders.

Шесть групп проверили независимый NumPy forward, BPR/L2 и конечные разности,
выборку, настоящее малое обучение, полный каталог с cold столбцом, остановку и
детерминированный перезапуск, сохранение RNG/threads и ранний отказ по памяти.
Независимый рецензент дополнительно проверил шесть Jacobian около epsilon/нуля
и L2-градиенты невыбранного пользователя и cold объекта. Блокирующих замечаний нет.

Проверки выполнены на Linux CPU с NumPy 2.2.6, SciPy 1.15.3 и Torch 2.8.0+cpu.
Это компонентная проверка, без полного датасета и без натурной приёмки Windows.
Восстановление — полный детерминированный перезапуск незавершённого fit; checkpoint
весов, оптимизатора и RNG не реализован. F08 и научный допуск этим не закрыты.

## Привязка доказательств

```json
{
  "status": "COMPONENT_CONTROLS_AND_INDEPENDENT_REVIEW_PASS",
  "method": "Two-Tower",
  "variant": "canonical-ID nonlinear MLP towers; normalized cosine; pairwise BPR",
  "source_sha256": {
    "MAG_REAL/scripts/r01_two_tower.py": "3c6383aad27ce409e3aec0ea2e5279cb930659272e1d00f5bb9f48e869fcd6d2",
    "scripts/check_r01_two_tower.py": "e83dd94fb7a3902a52e3d25cdbd2bf64f957c5abe3c5b2a5002beb525e0eb903",
    "MAG_REAL/scripts/r01_neural_adapters.py": "fc71a5307beed35620a5a66d27e5aaef1581e84335e2339fcd8e2962ce9f96b0"
  },
  "evidence_sha256": {
    "logs/r01_two_tower_20261228_105813_WGjneq.log": "2fa2425818b3ca2e82ffb227d0f15658fa406ca7b7cf1fc7ddb2ceae7d8f46a2",
    "logs/two_tower_boundary_review_20261228_110217_c0kqC3.log": "08c0d9cab020d8d95594ff162896f93e7b31286c300a8a40c7e52ff9dbb67c39",
    "logs/r01_two_tower_independent_review_20261228T080359Z_0c4159c4.json": "5b758077fcc761c9bd562f2c4e0c32732bf516ead8ead25de80567701a12a739"
  },
  "parameters": [
    "activation",
    "adam_beta1",
    "adam_beta2",
    "adam_epsilon",
    "batch_size",
    "bias_std",
    "catalog_policy",
    "device",
    "dtype",
    "empty_user_policy",
    "epochs",
    "input_encoding",
    "item_hidden_dims",
    "l2",
    "l2_scope",
    "learning_rate",
    "loss",
    "max_bytes",
    "negative_sampling",
    "normalization_epsilon",
    "optimizer",
    "output_dim",
    "samples_per_epoch",
    "sampling",
    "saturated_user_policy",
    "threads",
    "user_hidden_dims",
    "weight_init"
  ],
  "supersedes": "logs/r01_two_tower_component_20261228T080518Z_5270a90e.json (metadata field previously listed method keys, not parameter names)",
  "dependencies": [
    "numpy",
    "scipy",
    "torch"
  ],
  "source_files": [
    "r01_two_tower.py",
    "r01_neural_adapters.py"
  ],
  "recovery_status": "DETERMINISTIC_FULL_FIT_RESTART",
  "contract": {
    "encoding": "one-hot affine implemented as exact embedding lookup plus bias; mandatory nonlinear hidden layers in both towers",
    "normalization": "divide final vector by max(L2 norm, explicitly supplied epsilon)",
    "score": "full catalog dot product of normalized tower vectors",
    "loss": "mean softplus(score_negative-score_positive) plus l2/2 times all parameter squares, including all biases and unsampled rows",
    "sampling": "uniform user, uniform observed positive, uniform unobserved negative; explicit tags",
    "empty_or_saturated_user": "error; no hidden filtering or cold fallback",
    "initialization": "explicit xavier_uniform and explicit normal bias standard deviation; standard gain 1",
    "runtime": "CPU float32/float64, explicit threads/max_bytes; local RNG and restored Torch runtime",
    "catalog": "all input columns retained; cold items receive the declared item tower score",
    "configuration": "all numerical fields mandatory; test numbers are fixtures only"
  },
  "author_groups": 6,
  "independent_controls": "6 epsilon/zero normalization Jacobians and exact unsampled-user/cold-item all-parameter L2 gradients",
  "primary_sources": [
    "https://arxiv.org/abs/1205.2618",
    "https://www.tensorflow.org/recommenders/examples/basic_retrieval"
  ],
  "source_relationship": "Project-approved cosine BPR nonlinear-ID two-tower variant; not claimed identical to the TensorFlow Recommenders example loss",
  "scientific_qualification": false,
  "windows_acceptance": false,
  "optimizer_checkpoint": false,
  "memory_guarantee": "estimated adapter arrays before allocation; not OS RSS hard cap"
}
```
