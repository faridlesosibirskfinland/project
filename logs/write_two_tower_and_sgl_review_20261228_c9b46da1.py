"""Save completed component evidence; does not execute study models."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "MAG_REAL/scripts"))
import r01_two_tower


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def save(name, value, body):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    stem = ROOT / "logs" / (name + "_" + stamp)
    with stem.with_suffix(".json").open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")
    with stem.with_suffix(".md").open("x", encoding="utf-8") as file:
        file.write(body + "\n\n## Привязка доказательств\n\n```json\n")
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n```\n")
    print("CREATED:", stem.with_suffix(".json").relative_to(ROOT))
    print("CREATED:", stem.with_suffix(".md").relative_to(ROOT))


print("PURPOSE: record completed Two-Tower contract and independent SGL review")
common = "MAG_REAL/scripts/r01_neural_adapters.py"
sgl_sources = ["MAG_REAL/scripts/r01_sgl.py", "scripts/check_r01_sgl.py", common]
sgl_logs = [
    "logs/r01_sgl_adapters_20261228_110012_m38bH1.log",
    "logs/r01_sgl_csr_guard_20261228_110052_4clMPx.log",
    "logs/r01_sgl_float32_20261228_110217_06V0tX.log",
    "logs/sgl_exact_gradient_review_20261228_110020_Bh9OnO.log",
    "logs/sgl_primary_20261228T075506Z_d5f555cf.json",
]
sgl = dict(
    status="PASS_COMPONENT_ONLY", reviewer="ease_latency_review",
    source_sha256={f: sha(f) for f in sgl_sources},
    evidence_sha256={f: sha(f) for f in sgl_logs},
    independent_probe="logs/review_sgl_exact_gradient_20261228_c9b46da1.py",
    independent_probe_sha256=sha("logs/review_sgl_exact_gradient_20261228_c9b46da1.py"),
    primary_commit="c56328817daa6ebd7669cb9c0429a1f0f3dad5b9",
    author_groups="9 original + 1 float32; CSR affected group separately passed",
    inspected=["two independent fixed-size ED views per epoch", "uniform-user E positive-edge-count samples", "original graph BPR SUM and repeated sampled initial-embedding L2", "same-type full denominators including cold items", "repeated batch anchors are not deduplicated", "chunked InfoNCE exact first-order backward"],
    independent_controls=["scalar full-denominator loss and both gradients", "negative upstream multiplier and repeated positive IDs", "four chunk layouts", "shared leaf accumulates query and key gradients", "non-anchor candidates receive denominator gradients", "four retained tensors without logits", "cooperative backward cancellation"],
    max_abs_gradient_error=8.881784197001252e-16,
    blocking_findings=[], production_changed_by_reviewer=False,
    environment={"numpy":"2.2.6", "scipy":"1.15.3", "torch":"2.8.0+cpu", "platform":"Linux CPU"},
    limitations=["first-order autograd only", "array preflight is not OS RSS enforcement", "cancellation is cooperative between CPU kernels", "deterministic full-fit restart; no optimizer checkpoint", "no native Windows acceptance or scientific qualification", "no full data training or student speed measurement"],
)
if "--two-tower-only" not in sys.argv:
    save("r01_sgl_independent_review", sgl, """# Независимое ревью SGL-ED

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
приёмку на Windows, научный допуск, полный checkpoint или ограничение RSS операционной системой.""")

two_sources = ["MAG_REAL/scripts/r01_two_tower.py", "scripts/check_r01_two_tower.py", common]
two_logs = ["logs/r01_two_tower_20261228_105813_WGjneq.log", "logs/two_tower_boundary_review_20261228_110217_c0kqC3.log", "logs/r01_two_tower_independent_review_20261228T080359Z_0c4159c4.json"]
two = dict(
    status="COMPONENT_CONTROLS_AND_INDEPENDENT_REVIEW_PASS",
    method="Two-Tower", variant="canonical-ID nonlinear MLP towers; normalized cosine; pairwise BPR",
    source_sha256={f: sha(f) for f in two_sources},
    evidence_sha256={f: sha(f) for f in two_logs},
    parameters=sorted(r01_two_tower.PARAMETERS["Two-Tower"]),
    supersedes="logs/r01_two_tower_component_20261228T080518Z_5270a90e.json (metadata field previously listed method keys, not parameter names)",
    dependencies=list(r01_two_tower.DEPENDENCIES), source_files=list(r01_two_tower.SOURCE_FILES),
    recovery_status=r01_two_tower.RECOVERY_STATUS,
    contract={
        "encoding":"one-hot affine implemented as exact embedding lookup plus bias; mandatory nonlinear hidden layers in both towers",
        "normalization":"divide final vector by max(L2 norm, explicitly supplied epsilon)",
        "score":"full catalog dot product of normalized tower vectors",
        "loss":"mean softplus(score_negative-score_positive) plus l2/2 times all parameter squares, including all biases and unsampled rows",
        "sampling":"uniform user, uniform observed positive, uniform unobserved negative; explicit tags",
        "empty_or_saturated_user":"error; no hidden filtering or cold fallback",
        "initialization":"explicit xavier_uniform and explicit normal bias standard deviation; standard gain 1",
        "runtime":"CPU float32/float64, explicit threads/max_bytes; local RNG and restored Torch runtime",
        "catalog":"all input columns retained; cold items receive the declared item tower score",
        "configuration":"all numerical fields mandatory; test numbers are fixtures only",
    },
    author_groups=6,
    independent_controls="6 epsilon/zero normalization Jacobians and exact unsampled-user/cold-item all-parameter L2 gradients",
    primary_sources=["https://arxiv.org/abs/1205.2618", "https://www.tensorflow.org/recommenders/examples/basic_retrieval"],
    source_relationship="Project-approved cosine BPR nonlinear-ID two-tower variant; not claimed identical to the TensorFlow Recommenders example loss",
    scientific_qualification=False, windows_acceptance=False, optimizer_checkpoint=False,
    memory_guarantee="estimated adapter arrays before allocation; not OS RSS hard cap",
)
assert len(two["parameters"]) == 28 and "user_hidden_dims" in two["parameters"]
save("r01_two_tower_component", two, """# Two-Tower: реализованный контракт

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
весов, оптимизатора и RNG не реализован. F08 и научный допуск этим не закрыты.""")
print("STATUS: PASS; evidence saved; production and Git unchanged")
