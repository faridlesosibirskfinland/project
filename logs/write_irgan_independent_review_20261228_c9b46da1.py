"""Record read-only IRGAN review and the verified narrow input fix."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


print("PURPOSE: finalize independent IRGAN equations/source/input-boundary review")
source = "MAG_REAL/scripts/r01_irgan.py"
test = "scripts/check_r01_irgan.py"
assert sha(source) == "d2375d44eb540450026f5da00fe1aa80447dd5e8231edcf1b1928e9d92ad0073"
assert sha(test) == "a139527c84e7f4b30708a4d3be8fe6c62cc34887a8ae8bd517faec1086f75a9c"
new = '''    try:
        x = sparse.csr_matrix(matrix, dtype=p["dtype"], copy=True)
        # A constructed CSR may carry invalid indices. In particular -1
        # would silently mean the last item when later used to index Torch.
        x.check_format(full_check=True)
    except (ValueError, TypeError, OverflowError) as error:
        raise RuntimeError("IRGAN_MATRIX") from error
'''
old = '    x = sparse.csr_matrix(matrix, dtype=p["dtype"], copy=True)\n'
text = (ROOT / source).read_text()
assert text.count(new) == 1
restored = hashlib.sha256(text.replace(new, old).encode()).hexdigest()
assert restored == "69ab76adfa396699ab07d88803fd8cf07b9110aabb6684e6a97c78d2b03fbb32"
print("PASS: exact old source SHA recovered by removing only the CSR validation fix")
primary_receipt = "logs/r01_irgan_contract_20261228T080301Z_51acb773.json"
primary = json.loads((ROOT / primary_receipt).read_text())
snapshot = ROOT.parent / "irgan_primary_sources"
for item in primary["primary_sources"]:
    assert hashlib.sha256((snapshot / item["name"]).read_bytes()).hexdigest() == item["sha256"]
print("PASS: six frozen author source bytes match the source receipt")
evidence = [primary_receipt,
    "logs/r01_irgan_controls_20261228_110118_kZFpmN.log",
    "logs/irgan_input_boundary_review_20261228_110558_jCJZ0h.log",
    "logs/r01_irgan_csr_reviewfix_20261228_110633_1Iu7Bw.log",
    "logs/irgan_input_boundary_review_fixed_20261228_110714_kpaFYV.log",
    "logs/irgan_batch_primary_20261228T080627Z_4d6e1834.json",
    "logs/irgan_batch_primary_review_20261228_110622_Z7WwT2.log",
]
record = dict(
    status="PASS_COMPONENT_ONLY", reviewer="ease_latency_review",
    files={source:sha(source), test:sha(test)},
    evidence_sha256={f:sha(f) for f in evidence},
    exact_delta_previous_source_sha256=restored,
    source_review={
        "author_sources":"cf_gan, gen_model, dis_model, cf_dns, dis_model_dns, and independent utils.py read",
        "source_code_executed":False,
        "snapshot_files_outside_git":True,
        "utils_source_read_log_contains_retrieved_text":True,
        "utils_sha256":"9d5e7a813ba3766761915d7853bca2faad0bd808019c2765b27b206d55a2d040",
        "utils_batches":"Each input triple expands to two examples in positive/negative order; d_batch_pairs counts triples",
    },
    inspected_equations=[
        "Independent MF+bias G and D parameter sets; SGD phase changes only its own model",
        "D full-catalog softmax(G/temperature) samples with replacement, including observed positives and cold columns",
        "D vector TensorFlow objective corresponds to SUM BCE plus example-count times sampled half-square L2; repeated rows count repeatedly",
        "G p=softmax(G); q=(1-alpha)p+alpha uniform-positive; full catalog support",
        "G mean log-p score-function estimator uses detached (2 sigmoid(D)-1)*p/q; gradients cannot flow through D or the importance ratio",
        "G sampled L2 counts the user once and repeated sampled item/bias rows repeatedly",
        "DNS selects the largest score among uniform unobserved candidates at the beginning of each epoch; first candidate wins a tie",
        "One BPR-DNS SGD step per positive triple matches cf_dns.py; no hidden batching change",
        "Fixed explicit pretrain epochs and last-epoch selection replace external pickle and author test-best selection by the approved project contract",
        "Returned scorer uses final G and all input columns; no test-set access in the adapter",
    ],
    author_controls="Nine original groups, including scalar finite-difference complete micro-round, read without repeat; one added malformed-CSR group passed",
    independent_probe="Negative CSR column was accepted before fix and rejected with IRGAN_MATRIX after fix; no training rerun",
    finding={"id":"IRGAN_NEGATIVE_CSR_INDEX", "state":"CLOSED",
        "before":"Column -1 passed canonicalization and could mean the last Torch item",
        "fix":"Private CSR check_format(full_check=True) before sum_duplicates; typed conversion errors; tests for -1 and upper-bound column before model creation"},
    remaining_blocking_findings=[], production_changed_by_reviewer=False,
    environment={"numpy":"2.2.6", "scipy":"1.15.3", "torch":"2.8.0+cpu", "platform":"Linux CPU"},
    limits=["No study hyperparameters registered by this component", "No scientific qualification or native Windows acceptance", "No external primary training run", "Cooperative stopping between CPU kernels", "Array allocation preflight is not OS RSS enforcement", "Full-fit deterministic restart; no optimizer/RNG epoch checkpoint"],
)
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
stem = ROOT / "logs" / ("r01_irgan_independent_review_" + stamp)
with stem.with_suffix(".json").open("x", encoding="utf-8") as file:
    json.dump(record, file, ensure_ascii=False, indent=2)
    file.write("\n")
body = """# Независимое ревью IRGAN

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

"""
with stem.with_suffix(".md").open("x", encoding="utf-8") as file:
    file.write(body + "```json\n" + json.dumps(record, ensure_ascii=False, indent=2) + "\n```\n")
print("CREATED:", stem.with_suffix(".json").relative_to(ROOT))
print("CREATED:", stem.with_suffix(".md").relative_to(ROOT))
print("STATUS: PASS_COMPONENT_ONLY; final source and evidence bound")
