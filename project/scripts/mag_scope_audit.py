"""Аудит предложения MAG-SCOPE-2.0. Только чтение матрицы и подготовка отчёта."""
import contextlib, hashlib, itertools, json, math, sys, traceback, uuid, shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
refs={
  "sur": "https://link.springer.com/book/10.1007/978-1-0716-2197-4",
  "rb": "https://recbole.io/docs/user_guide/model_intro.html",
  "su": "https://surprise.readthedocs.io/en/stable/prediction_algorithms_package.html",
  "cr": "https://github.com/recsearch/FuxiCTR",
  "mm": "https://github.com/enoche/MMRec",
  "cd": "https://github.com/RUCAIBox/RecBole-CDR",
  "dp": "https://github.com/irecsys/DeepCARSKit",
  "mc": "https://github.com/irecsys/MCRecKit",
  "tm": "https://github.com/tsinghua-fib-lab/MBGCN",
  "st": "https://github.com/rn5l/session-rec",
  "p5": "https://github.com/jeykigung/P5/blob/main/README.md",
  "go": "https://snap.stanford.edu/data/loc-Gowalla.html",
  "ur": "https://archive.ics.uci.edu/dataset/232/restaurant%2Bconsumer%2Bdata",
  "kg2": "https://github.com/xiangwang1223/knowledge_graph_attention_network/blob/master/Data/README.md?plain=1",
  "mi": "https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md?plain=1",
  "mp": "https://www.aicrowd.com/challenges/spotify-million-playlist-dataset-challenge",
  "tig": "https://github.com/NonameUntitled/tiger",
  "ab": "https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html",
  "bundle": "https://github.com/cjx0525/BGCN",
  "recip": "https://github.com/zhengbw0324/ReSeq",
  "r": "https://github.com/MaurizioFD/RecSys2019_DeepLearning_Evaluation",
  "lf": "https://github.com/lyst/lightfm",
  "co": "https://github.com/usaito/unbiased-pairwise-rec",
  "bas": "https://github.com/9270123a/A-Next-Basket-Recommendation-Reality-Check",
  "lt": "https://github.com/recommenders-team/recommenders/blob/main/examples/00_quick_start/README.md",
  "sn": "https://github.com/rn5l/session-rec/blob/master/algorithms/knn/vsknn.py",
  "sim": "https://github.com/Applied-Machine-Learning-Lab/KuaiSim",
  "kbr": "https://github.com/RUCAIBox/CRSLab",
  "gp": "https://github.com/CrowdDynamicsLab/GroupIM",
  "nn": "https://github.com/benfred/implicit",
  "obo": "https://github.com/st-tech/zr-obp",
  "stn": "https://github.com/yingtaoluo/Spatial-Temporal-Attention-Network-for-POI-Recommendation/blob/master/README.md",
  "cm": "https://github.com/RUCAIBox/CRRS",
  "lib": "https://github.com/guoguibing/librec",
  "band": "https://zr-obp.readthedocs.io/en/latest/_autosummary/obp.policy.linear.html",
  "ev": "https://proceedings.mlr.press/v48/schnabel16.pdf#page=2",
  "br": "https://github.com/yiyanxu/diffrec",
  "bs": "https://github.com/CRIPAC-DIG/SR-GNN",
  "movie": "https://files.grouplens.org/datasets/movielens/ml-20m-README.html",
  "ap": "https://arxiv.org/abs/1709.05135",
  "ll": "https://github.com/RUCAIBox/LLMRank",
  "field": "https://github.com/chongminggao/KuaiRand/blob/main/README.md",
  "gr": "https://github.com/hidasib/GRU4Rec/blob/master/README.md?plain=1",
  "ne": "https://github.com/hexiangnan/neural_collaborative_filtering",
  "lg": "https://github.com/kuandeng/LightGCN",
  "va": "https://github.com/dawenl/vae_cf",
  "sa": "https://github.com/kang205/SASRec/blob/master/README.md?plain=1",
  "tif": "https://github.com/HaojiHu/TIFUKNN",
  "ir": "https://github.com/geek-ai/irgan",
  "h": "https://github.com/JiachengLi1995/TiSASRec",
  "pm": "https://arxiv.org/abs/1311.1704",
  "d": "https://cornac.readthedocs.io/en/v2.3.0/_modules/cornac/models/ctr/recom_ctr.html",
  "c": "https://github.com/david-cortes/hpfrec/blob/master/README.md",
  "em": "https://arxiv.org/abs/1603.04259",
  "e": "https://github.com/mjugo/StreamingRec",
  "rps": "https://github.com/gtshs2/Autorec",
  "srv": "https://arxiv.org/abs/2010.11060",
  "ltm": "https://arxiv.org/abs/2309.11723",
  "bert": "https://github.com/FeiSun/BERT4Rec",
  "gb": "https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html",
  "bpm2": "https://github.com/LoryPack/BPMF",
  "kg3": "https://github.com/xiangwang1223/knowledge_graph_attention_network"
}
# Оценка по публикациям и каталогам, не результаты выполнения.
catalog="""L rb Random MostPopular AsymKNN ItemKNN SLIM BPR-MF RecVAE NGCF SGL FPMC Caser RepeatNet NARM CKE KGCN RippleNet LR FM DeepFM DCN-V2 Wide&Deep AutoInt LightGBM EASE
L nn ItemKNN-BM25 iALS
L r UserKNN P3α RP3β PureSVD
A ne NeuMF
A va MultiDAE MultiVAE
A lg LightGCN
A br DiffRec
A ir IRGAN
A lf LightFM
A gr GRU4Rec
A sa SASRec
A bert BERT4Rec
P tig TIGER
A p5 P5
U st SKNN
L sn V-SKNN
A bs SR-GNN
A tif TIFU-KNN
U bas DREAM
L dp NeuCMFi
A stn STAN
A kg3 KGAT
L lib SocialMF TrustSVD
L mm VBPR MMGCN FREEDOM
A tm MBGCN
L cd CMF EMCDR CoNet
A gp GroupIM
L kbr KBRD KGSF
L lt NRMS NAML LSTUR
L gb LambdaMART
L su Bias UserKNN-Means ItemKNN-Means SlopeOne CoClustering BiasedMF SVD++ NMF
P bpm2 BPMF
U rb GC-MC
L mc IndNeuMF MONeuMF
L cr FFM
U co IPS-MF
L band LinUCB
L sim DDPG
M - RecentPop KMeans-Pop KMeans-UserKNN GenreCos TFIDF-Cos CohortPop DemoFM CF+CBF SwitchHybrid Markov-1 PersonalFreq LastBasket CoVisit Apriori-Lift ContextPop ContextFM GeoPop FeasiblePop CaseKNN WeightedUtility RuleFilter AllEvents-BPR MeanGroup LeastMisery MentionKNN PastCTR OriginalOrder MMR LongTail-xQuAD PlaylistKNN TrackCooccur GlobalMean PriorCTR MF-Naive UniformPolicy GreedyPolicy SoftmaxPolicy MyopicPolicy
U S35 Two-Tower
U S53 TextEncoder-Cos"""
# Коды обозначают оценку пригодности на уровне постановки.
reviews="""R01 B Разделить бинарную историю и динамику. RecentPop требует времени, Random является контролем. Уточнить нормировку и веса iALS, objective Two-Tower, вариант IRGAN. Указать долю новых целей вне каталога.
R02 A Реконструкция, без причинных и временных выводов. Нужна маска гарантированно известных вершин. Готовые тестовые связи нельзя использовать в графе или при negative sampling.
R03 B TFIDF по названию и жанрам не равен анализу описания. Определить компоненты CF+CBF. Сравнить с каждой по отдельности. SwitchHybrid может не переключаться при отсечении холодных пользователей.
R04 B Для переноса из R01 проверить снимок текста и отсутствие самих целевых отзывов. Задать версию энкодера и время предобучения. Без дат только отдельная статическая задача.
R05 B Отключить ненаблюдавшиеся identity embeddings. Для DemoFM убрать ID нового пользователя. Зафиксировать словарь групп и режим неизвестного профиля. Разделить вклад возраста и популярности.
R06 B MostPopular при полностью скрытых объектах превращается в порядок ничьих. Не считать вторым независимым контролем при совпадении Random. SwitchHybrid может стать чистой CBF. Нужен энкодер объектов без обученного ID.
R07 B Для пакетных оценок с одинаковым временем нет однозначной следующей позиции. Исключить неоднозначные переходы с отчётом потерь или выделить next-set. Повторяемость проверить до включения RepeatNet.
R08 B Семантические ID TIGER обучать без теста. P5 ограничить одной задачей и допустимым словарём. Общий K, бюджет декодирования, обработка коллизий. Разделить влияние контента и генерации.
R09 A Удалить идентификацию по будущим кликам. Для SASRec определить анонимный режим, одинаковое усечение истории. Зафиксировать вес длинных сессий.
R10 A Отделить повторные цели от новых. У LastBasket задать порядок товаров и заполнение коротких списков. Разделить достижимую и полную корзину, указать долю неизвестных товаров.
R11 A Задать закон маски, минимальную корзину, поддержку и агрегацию правил. CoVisit может совпасть с ненормированным ItemKNN. Сравнить формулы.
R12 B У STAN проверить использование времени целевого события. Выделить вариант с заданным временем запроса или модификацию без него. Общая задача следующего места не даёт знать время прибытия.
R13 C Вынести MostPopular без фильтра из соревнования по качеству. Разделить проверку ограничений и порядок допустимых объектов. Нет эталона обязательности правил. При малом числе размеченных кандидатов K=10 может исчерпать пул.
R14 B Контроль с отключёнными связями в одной архитектуре необходим для атрибуции эффекта. Разрешить общий OOV для отсутствующих сущностей. Источник рёбер проверять отдельно.
R15 B Для VBPR уточнить visual-only или конкатенацию признаков. Для каждого многомодального метода добавить отключение каждой модальности. Отдельно оценить стоимость внешних эмбеддингов.
R16 C Без времени нельзя доказать предшествование просмотров покупке. Требовать версию с временными метками или отдельно согласовать статическую задачу.
R17 B Только пользователи с известным прошлым к срезу. Отдельно перенос с нулевой и ненулевой целевой историей. Для нулевой истории BPR требует явного запасного правила.
R18 B По одним членствам сравнивать агрегаторы общего скорера. Строить группы без целевого чекина. При пересечении участников учитывать зависимость либо ограничиться описанием.
R19 B Определить разметку предложений в ответе, исключить простые упоминания, сохранить контекст до ответа. Не трактовать факт предложения как принятие фильма.
R20 B Ранжировать внутри показа. Сравнить NAML с доступными полями без недоступного тела новости. PastCTR вычислять на строго предшествующих показах. Определить обработку групп одного класса и MRR с несколькими кликами.
R21 A Фиксировать исходный список и достижимый потолок. Выбрать функцию разнообразия и порог хвоста. Считать также nDCG с полным знаменателем, а не только среди попавших в пул.
R22 C Канал выдачи данных закрыт. В режиме только названия все ID-контроли лишены начальных треков. Добавить текстовый контроль, отдельно скрывать продолжение и случайные треки.
R23 B Системное сравнение допустимо. Развести оценки, бинарные входы, время и признаки. Для BiasedMF и SVD++ запретить произвольное округление оценок до ранжирования. Совпадающие результаты R01 не считать повторным свидетельством.
X01 C Проверить шкалу рейтингов и реализацию GC-MC с многоклассовой реконструкцией. Одноимённый implicit GCMC не годится автоматически. Указать клиппинг прогнозов и холодные ID.
X02 B Доверие направленное. Не выводить причинную пользу социальной связи по статическому графу. Добавить контроль той же модели без доверия.
X03 B FM должен предсказывать рейтинг, не вероятность клика. Зафиксировать регрессионную потерю. Исключить контекст, известный только после события.
X04 A Для общей оценки единая шкала и маска. Сравнение аспектов только на общей подвыборке между моделями с соответствующим выходом.
X05 A LogLoss и AUC по размеченным строкам. Без групп показов не строить nDCG. Нужны единые правила пропусков, хеширования и калибровки.
X06 C S71 посвящён implicit pairwise. Для MSE нужен IPS для рейтингов, общий базовый MF, известная или отдельно оценённая вероятность наблюдения и анализ чувствительности. Случайный тест оставить закрытым.
X07 C Лог одной позиции допускает оценку замороженного правила при поддержке и корректных вероятностях. Проверить влияние других позиций. Не оценивать по нему траекторию обучения LinUCB.
X08 B Для DDPG задать отображение непрерывного действия в список. Уравнять множество действий, горизонты, бюджет взаимодействий и сценарии. Общий симулятор ограничивает перенос вывода."""
profiles="""ML1 ML20 ML100|Оценки и жанры подходят для кино. ML20 не источник демографии. Проверить набор пользователей на временной границе и массовые оценки. Общая платформа, возможное пересечение. [movie]
OR|Счёт задаёт естественную корзину. Исключить отмену как положительную цель, не отменять прошлое задним числом. Отделить опт от розницы при наличии признака.
GO|Время и география подходят для посещений. Высокая кардинальность мест. Заранее измерить долю новых мест вне каталога. [go]
AB AS AT|Категории отзывов, не покупок. Сравнить сырой и отфильтрованный выпуск раздельно. 5-core по всему будущему влияет на отбор. Перекрытие пользователей и одновременные отзывы. [ab]
AZ|Уточнить parent_asin против asin. Не переносить соответствие ID из 2014. Нужен снимок описания без будущих агрегатов.
LF|Счётчики артистов пригодны для статического CF и счётной модели, не для последовательностей. Не подменять LFM-1b.
YC DG|Анонимные клики. Подтвердить первичный выпуск, событие view, границы сессий, единицы смещения DG. Пакет с готовыми последовательностями может потерять глобальные даты. [bs]
TF|При отсутствии номера заказа клиент-день является прокси корзины. Измерить эффект объединения заказов, исключить внутренний порядок.
IC|Локальный номер заказа пригоден для следующей корзины. Не назначать единую календарную границу. Использовать только размеченные заказы.
NY TK|Городские траектории. Два среза одной платформы. Проверить часовой пояс, отбор пользователей, временные поля и право использования координат. [stn]
UR|Есть профили и оценки ресторанов. Жёсткость ограничений не размечена. Нужна отдельная спецификация синтетических требований. [ur]
KA KL KY|Пакет KGAT предоставляет три подготовленных графа. Зафиксировать train/test, соответствие ID и происхождение связей. Нельзя приравнивать их к сырым Amazon, Last.fm и Yelp. [kg2]
MB MS|Пакеты с заранее извлечёнными признаками пригодны для сравнения при одном кодировщике. Проверить покрытие, порядок векторов, возможное пересечение MS и AS. [mm]
TM|Код и каталог Tmall существуют. Наличие времён всех типов событий из этого не следует. [tm]
CD DC|Производные AB и AS. Проверить стабильность reviewerID, вести единый учёт пользователей и исключить дубли товаров. Два направления дают связанные оценки. [cd]
WE|Проверить способ конструирования групп и доступность состава до прогноза. Цель не должна одновременно определять признаки участников. [gp]
RD|Диалоги на уровне реплик, разделение по целым диалогам. Проверить разметку предложений и версию внешнего графа. [kbr]
MI|MIND-small содержит train и dev. Предложено закрыть dev, отделить валидацию внутри train, проверить порядок времени и повтор пользователей. Локальный результат не равен официальному test. [mi]
MP|AIcrowd прямо указывает прекращение загрузки. Локальное право и наличие файлов не подтверждены. Не подменять другой коллекцией автоматически. [mp]
CI EP|Графы доверия и явные рейтинги. Проверить точный выпуск, направления, дубли и пропуски дат. [lib]
DP TR|DeepCARSKit указывает оба набора. Проверить смысл каждого контекстного поля на момент предсказания. [dp]
YM OT|MCRecKit перечисляет оба набора. Требуется словарь аспектов и проверка независимости целевой общей оценки от признаков. [mc]
CR AV|Табличный CTR. Уточнить конкурсный релиз и доступность меток, исключить скрытый конкурсный test. Для AV проверить временное разделение. [cr]
CO Y3|Случайная часть годится для проверки на другом механизме отбора. Развести случайный показ и наблюдаемый ответ. Проверить лицензию Webscope и общность пользователей. [ev]
OB|Нужен журнал с корректной склонностью выбора для конкретной позиции и политики. Показать поддержку, эффективный размер и максимальные веса. [obo]
KS|Разделить версию KuaiRand, веса отклика и код KuaiSim. Отсутствие хотя бы одного артефакта блокирует воспроизведение. [sim]"""
def check(x,msg):
    if not x:
        raise ValueError(msg)
def now():
    return datetime.now().astimezone()
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def audit():
    root=Path('research')
    src=root/'MAG_SCOPE_V2.json'
    log=Path('logs/mag_scope_v2_20261224_150311_25aac07cd043.log').read_text()
    for name in (src,src.with_suffix('.md'),Path('scripts/mag_scope_v2.py')):
        check(f'VERIFIED {name} {sha(name)}' in log,str(name))
    check('STATUS=PASS EXIT=0' in log and log.count('PREFIX=PASS')==4,'import')
    d=json.loads(src.read_text())
    g,b,p,c=d['groups'],d['blocks'],d['dataset_profiles'],d['cells']
    md=src.with_suffix('.md').read_text()
    sources={x['code']:x['url'] for x in d['sources']}
    family={m:k for k,v in g.items() for m in v['methods']}
    check(len(family)==sum(len(v['methods']) for v in g.values()),'cross-list')
    check(d['proposal_only'] is True and d['execution_allowed'] is False,'flags')
    for section in (g,p,b):
        for k,v in section.items():
            check(set(v['sources'])<=sources.keys(),k)
            check(v['label'] in md and v.get('conditions',v.get('eligibility',v.get('notes'))) in md,k+' MD')
    expected=Counter((k,a,m,family[m],role) for k,v in b.items() for a in v['datasets']
        for field,role in [('controls','control'),('challengers','candidate')] for m in v[field])
    keys=('task','dataset','method','group','role')
    check(expected==Counter(tuple(x[k] for k in keys) for x in c),'cells')
    check(all(x['execution_allowed'] is False and x['eligibility']=='UNVERIFIED' for x in c),'cells locked')
    ids=[(x['task'],x['dataset'],x['method']) for x in c]
    check(len(ids)==len(set(ids)) and {a for _,a,_ in ids}==p.keys() and {m for _,_,m in ids}==family.keys(),'coverage')
    evidence={}
    for row in catalog.splitlines():
        status,ref,*ms=row.split()
        check(ref in refs or ref in sources or ref=='-',ref)
        for m in ms:
            check(m not in evidence,m)
            evidence[m]=dict(status=status,source=ref,group=family[m],tasks=sorted({k for k,a,n in ids if n==m}))
    check(evidence.keys()==family.keys(),family.keys()-evidence.keys())
    issues={k:dict(level=l,reason=r) for k,l,r in (row.split(' ',2) for row in reviews.splitlines())}
    ds={k:s for row in profiles.splitlines() for keys,s in [row.split('|')] for k in keys.split()}
    check(issues.keys()==b.keys() and ds.keys()==p.keys(),'review coverage')
    pair=defaultdict(list)
    repeat=defaultdict(list)
    for k,a,m in ids:
        pair[k,a].append(m)
        repeat[a,m].append(k)
    total=sum(math.comb(len(v),2) for v in pair.values())
    categories=Counter(v['status'] for v in evidence.values())
    sole=[k for k,v in g.items() if not any(t.startswith('R') for m in v['methods'] for t in evidence[m]['tasks'])]
    single=[m for m,x in evidence.items() if len(x['tasks'])==1]
    stats=dict(groups=len(g),methods=len(family),dataset_profiles=len(p),tasks=len(b),ranking=sum(k.startswith('R') for k in b),pairs=len(pair),cells=len(ids))
    check(stats==d['counts'],'counts')
    print('JSON/MD + journal PASS',stats)
    print('code',dict(categories),'one_task',len(single),'only_X',sole,'repeated_excess',len(ids)-len(repeat),'pair_slots',total)
    print('platform_snapshot',Path('/proc/meminfo').read_text().splitlines()[:3], 'free_disk_GiB',round(shutil.disk_usage('.').free/2**30,1))
    out=dict(input_sha256=sha(src),execution_allowed=False,counts=stats,code_counts=categories,methods=evidence,tasks=issues,profiles=ds,
             repeated=[dict(profile=a,method=m,tasks=v) for (a,m),v in repeat.items() if len(v)>1],only_X=sole,one_task=single,
             cells=[dict(**x,level=issues[x['task']]['level'],code=evidence[x['method']]['status'],access='CHANNEL_CLOSED' if x['dataset']=='MP' else 'UNVERIFIED') for x in c],references=refs)
    report=['# MAG · Приложение к независимому аудиту V2','24.12.2026 · Предложение. Исполнение запрещено.',
    f'Вход SHA-256 `{sha(src)}`. Структура и флаги совпали с описанием. {len(ids)} ячеек, {total} возможных неупорядоченных пар внутри блоков до проверки сопоставимости. Уникальных пар профиль–обозначение {len(repeat)}. Повторных вхождений сверх первого {len(ids)-len(repeat)}. В одной задаче встречаются {len(single)} обозначений. Только X охватывает {", ".join(sole)}.',
    '## 1. Задачи и границы прямого сравнения',
    'A — имеется естественный единый тест при выполнении условий. B — нужны варианты входов или отдельные режимы. C — требуется разрешить существенное препятствие хотя бы для части сравнения. Буква характеризует постановку. Все ячейки остаются UNVERIFIED.',
    '|Задача|Режим|Ячеек|Условия допуска и риск|','|---|---|---|---|']
    for k,v in issues.items():
        report.append(f"|{k}|{v['level']}|{sum(t==k for t,a,m in ids)}|{v['reason']}|")
    report+=['','## 2. Профили','Коды S отсылают к §8 исходной V2. Дополнительные ссылки приведены в конце. Проверка описаний не подтверждает выдачу файлов, разрешение на использование и качество конкретной версии.',
             '|Профиль|Основание V2|Применимость и обязательная проверка|','|---|---|---|']
    for a,v in p.items():
        report.append(f"|{a}|{', '.join(v['sources'])}|{ds[a]}|")
    report+=['','## 3. Реализации по всем обозначениям',
        'A — найден проект авторов или связанный с публикацией репозиторий. L — каталог, библиотека или документированный базовый алгоритм. P — сторонний порт. M — требуется точная спецификация правила MAG или сборка из компонентов. U — найденный материал недостаточен для идентификации нужного варианта. A/L/P не подтверждают совпадение формулы, сплита, зависимостей и лицензии. Наличие ссылки не означает успешный запуск. M и U не означают отсутствия кода в мире.',
        'Числа по обозначениям — '+str(dict(categories))+'.',
        '|Группа|Обозначение|Код|Свидетельство|Задачи|','|---|---|---|---|']
    for m,f in family.items():
        v=evidence[m]
        r=v['source']
        link=f"[{r}]({refs.get(r,sources.get(r))})" if r!='-' else 'локальная спецификация'
        report.append(f"|{f}|{m}|{v['status']}|{link}|{', '.join(v['tasks'])}|")
    report+=['','## 4. Повторное использование','Общие обозначения не гарантируют одинаковую конфигурацию.','|Блоки|Профиль|Общие обозначения|','|---|---|---|']
    for (k,a),(j,z) in itertools.combinations(pair,2):
        inter=set(pair[k,a])&set(pair[j,z])
        if a==z and inter:
            report.append(f"|{k}/{j}|{a}|{', '.join(sorted(inter))}|")
    report+=['','## 5. Арифметические сценарии','Один массив float64. Размер каталога до временного среза неизвестен. Числа задают сценарии, а не измерения.', '|I|ГиБ|','|---|---|']
    for i in [3900,27278,32768,100000,259204]:
        report.append(f'|{i}|{8*i*i/2**30:.3f}|')
    report+=['','## 6. Указатель дополнительных источников']+[f'- [{k}]({url})' for k,url in refs.items()]
    target=root/'MAG_SCOPE_V2_AUDIT_TABLES'
    for ext,raw in [('.json',json.dumps(out,ensure_ascii=False,indent=1)),('.md','\n'.join(report)+'\n')]:
        path=target.with_suffix(ext)
        if not path.exists():
            with path.open('x') as h:
                h.write(raw)
        check(path.read_text()==raw,'preserve '+str(path))
        print(path,sha(path))
    check(json.loads(target.with_suffix('.json').read_text())==out,'roundtrip')
class Mirror:
    def __init__(self,stream,f):
        self.stream,self.f=stream,f
    def write(self,s):
        for h in (self.stream,self.f):
            h.write(s)
            h.flush()
    def flush(self):
        self.f.flush()
if __name__=='__main__':
    Path('logs').mkdir(exist_ok=True)
    name=Path('logs')/f'mag_scope_audit_{now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex}.log'
    with name.open('x') as f,contextlib.redirect_stdout(Mirror(sys.stdout,f)),contextlib.redirect_stderr(Mirror(sys.stderr,f)):
        print(now(),name,'INIT INCOMPLETE, TODO unassigned, проверка JSON и генерация таблиц, без экспериментов')
        rc=1
        try:
            audit()
            rc=0
        except BaseException:
            traceback.print_exc()
        finally:
            print(now(),'PASS' if not rc else 'FAIL','exit',rc)
    sys.exit(rc)
