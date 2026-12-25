# MAG · Классификация и план сопоставимых экспериментов

**24 декабря 2026 г. · MAG-SCOPE-2.0 · Проект для согласования в рамках INIT**

Пользователь задал расширенный охват. Исследование должно охватить типичных представителей по классификации рекомендательных систем и характерные для них наборы данных. Результаты должны оставаться сопоставимыми. Первоначальная формулировка цели сохраняется.

**Рекомендация.** Сравнивать методы на двух уровнях. Сначала поставить разным семействам одну задачу на общих данных. Затем проверить каждый метод в его характерном сценарии с подходящими контролями. В качестве основной единицы вывода использовать конкретную реализацию в заданных условиях.

Состав таблиц, модели, версии данных, правила, числа и этапы ниже предложены для обсуждения. Данные не скачивались. Пригодность конкретных файлов, доступ, лицензии, мощность выборок и выполнимость по ресурсам ещё не подтверждены. Эксперименты не проводились.

**Охват проекта матрицы.** 35 рабочих групп, 122 уникальных обозначения моделей, контрольных правил и вариантов, 41 профиль данных. Предложены 23 задачи ранжирования и 8 смежных задач. Получено 68 сочетаний «задача × профиль» и 538 потенциальных ячеек «задача × профиль × метод». Это не число независимых датасетов или запусков. Одни и те же данные могут использоваться в разных задачах. Настройки, повторные обучения и измерения ещё не развёрнуты в пробы.

**Навигация.** §1 — прямое сравнение. §2 — классификация. §3 — представители. §4 — матрица. §5 — профили данных. §6 — расчёты и ограничения. §7 — изменения INIT. §8 — источники.

## 1. Как получить прямое сравнение

Первый практический вопрос — как меняется качество рекомендаций для одних и тех же людей, если вместо ItemKNN использовать факторизацию, графовую сеть, последовательную или гибридную модель?

| Проверка | Как её поставить | Что можно заключить |
|---|---|---|
| R01. Переносимость между доменами | Для каждого из пяти наборов заново обучить одну и ту же панель методов на положительных взаимодействиях. Зафиксировать протокол до теста. | Где меняются парные разности и порядок реализаций. По одному набору на домен причинный эффект домена не установить. |
| R23. Прямое сравнение разных семейств | На ML1 и ML20 сохранить тех же пользователей, момент прогноза, кандидатов, целевые фильмы и оценщик R01. Сравнить 12 способов выдачи. | Какая система лучше решает эту задачу. Если входные данные различаются, отдельно оценить вклад дополнительной информации. |
| R07 и R08. Генерация и сортировка | Использовать идентичные префиксы истории, словарь кандидатов и правильный следующий объект. SASRec выступает общим контролем. | Как генерация влияет на попадание в список, долю корректных ID и задержку. |
| R10 и R11. Покупки | На одних заказах разделить прогноз следующей корзины и дополнение видимой части текущей. | Для какой задачи полезны повторные покупки и правила совместной встречаемости. |
| R02 и R14. Внешние знания | Дать каждой паре моделей одинаковые скрытые связи. В одной версии разрешить дополнительные рёбра графа знаний. | Прибавка от доступных сведений о сущностях, если все остальные различия устранены в контрольном варианте. |

**Пример одной тестовой записи R23.** На дату t человек уже оценил фильмы A и B. В каталоге доступны C, D и E. После t он высоко оценил D. Все методы получают кандидатов C, D, E. SVD++ сортирует фильмы по прогнозу оценки, SASRec по баллу из последнего доступного префикса, LightFM по гибридному баллу. Если D стоит вторым, то при одной релевантной позиции nDCG@10 = 1/log₂(3) ≈ 0,631 и Recall@10 = 1. Это контрольный расчёт на условных данных. Ошибку прогноза звёзд для тех же пользователей оценивают отдельно в X01.

### Условия сопоставимости

1. **Одинаковая задача и информация.** Сравнить алгоритмы на общем входе. Пример — iALS, BPR-MF и EASE на одинаковой бинарной матрице. Учитывать стоимость отбора параметров, обучения и выдачи отдельно.
2. **Одинаковая задача, разные признаки.** Сравнить готовые системы. Явно пометить доступ к численной оценке, порядку, тексту, графу и внешним моделям. Для факторного вывода провести абляцию с той же архитектурой, но без дополнительного признака. Пары без такой абляции не доказывают пользу одного признака.
3. **Разные данные, одна задача.** Для каждой пары методов считать результаты только по пересечению наборов с совпадающими условиями. Публиковать размер пересечения. Общий контроль позволяет показать относительное положение метода. Через общий контроль нельзя доказать превосходство двух методов, которые не встречались напрямую.
4. **Разные задачи.** Представлять раздельные таблицы. Например, nDCG на каталоге и nDCG среди показанных новостей имеют разный смысл. Не объединять их в одну шкалу. Среднее по RMSE, AUC, награде политики и nDCG не определяет универсальную полезность.

## 2. Основание классификации

Тип системы определяют сразу несколько признаков. Справочник S01, обзор S03 и документация S05 используют разные основания. В MAG их удобно хранить раздельно.

| Ось | Значения | Как использовать |
|---|---|---|
| Источники информации | Частота, история многих пользователей, содержание, профиль, контекст, ограничения, связи доверия, внешние знания, гибриды | Контролировать доступность признаков. |
| Механизм | Соседи, кластеры, правила, факторизация, регрессия, деревья, случайные блуждания, нейронные сети, генерация, обучение политик | Выбирать представителей и контрольные реализации. |
| Задача | Новые объекты, следующий шаг, корзина, диалог, группа, выдача из показов, предсказание оценки и другие | Задаёт запрос, ответы, выборку и метрики. |
| Условия | Холодный старт, повторные события, перенос, разные модальности, масштаб, ограничения времени и памяти | Строить срезы и эксперименты с отключением отдельных признаков. |
| Стадия | Отбор кандидатов, ранжирование, переранжирование, последовательность действий | Измерять компонент и весь путь. Отдельно проверять потерю качества при приближённом поиске. |

Например, LightGCN — графовый метод коллаборативной фильтрации, а KGAT дополнительно использует внешний граф. Для нечёткого пользовательского требования может подойти рассуждение по аналогии. При наличии жёстких ограничений нужна отдельная проверка выполнимости. Совпадение слова «знания» в названиях не делает KGAT и фильтр ограничений взаимозаменяемыми.

**Граница охвата.** Таблица — рабочая систематизация, в которой каждому варианту назначена одна основная группа для учёта. Это не общепринятый перечень непересекающихся классов. Вариант попадает в перечень по наличию описанного механизма и проверяемого сценария либо как явно обозначенный контроль MAG. Для каждой группы до фиксации протокола проверить исходную публикацию, реализацию, воспроизводимость и основания выбора. Если класс представлен единственной моделью, вывод ограничить этой реализацией. Методы объяснения, приватность, федеративное обучение, справедливость, устойчивость к атакам и инфраструктура ANN могут задавать дополнительные условия. Для их самостоятельного сравнения нужны отдельные исходы и согласование.

## 3. Представители по группам

В последнем столбце перечислены все блоки, в которых встречается хотя бы один вариант данной группы. Обозначения MAG относятся к локальным правилам и контрольным комбинациям. Ссылки дают опорные источники по группам.

| ID | Группа и варианты | Механизм и ограничения | Блоки |
|---|---|---|---|
| F01 | **Контрольные стратегии**. Random, MostPopular, RecentPop | Случайный порядок, частота и частота за прошлое окно. Отделяют персонализацию от популярности. [S05](https://recbole.io/docs/user_guide/model_intro.html) [S07](https://arxiv.org/pdf/2203.01155) | R01, R02, R03, R04, R05, R06, R07, R08, R09, R10, R11, R12, R13, R14, R15, R16, R17, R18, R19, R20, R22, R23 |
| F02 | **Соседство по взаимодействиям**. UserKNN, ItemKNN, ItemKNN-BM25, AsymKNN | Сходство пользователей или объектов. BM25 здесь способ взвешивания, а не отдельная задача. [S26](https://github.com/benfred/implicit) [S05](https://recbole.io/docs/user_guide/model_intro.html) | R01, R02, R03, R04, R07, R08, R09, R10, R11, R22, R23 |
| F03 | **Кластерная фильтрация**. KMeans-Pop, KMeans-UserKNN | Варианты MAG. Частоты в кластере и локальный поиск соседей. Сравнить с глобальным Pop и полным UserKNN. Учесть цену кластеризации. [S34](https://www.inderscience.com/info/inarticle.php?artid=90866) | R01 |
| F04 | **Случайные блуждания**. P3α, RP3β | Пути пользователь–объект. Проверить эффект коррекции популярности. [S07](https://arxiv.org/pdf/2203.01155) | R01, R02 |
| F05 | **Линейные модели**. SLIM, EASE | Сравнить разреженные и плотные веса. До EASE оценить квадратичную память. [S28](https://arxiv.org/abs/1905.03375) [S07](https://arxiv.org/pdf/2203.01155) | R01, R02, R23 |
| F06 | **Факторизация для неявного сигнала**. iALS, BPR-MF, PureSVD | Различаются целевой функцией и способом обучения. BPR здесь реализован с матричной факторизацией. [S26](https://github.com/benfred/implicit) [S27](https://arxiv.org/abs/1205.2618) [S07](https://arxiv.org/pdf/2203.01155) | R01, R02, R03, R04, R07, R14, R15, R16, R17, R23 |
| F07 | **Нейронное взаимодействие**. NeuMF, Two-Tower | Сравнить нелинейный скорер и раздельное кодирование. В полном каталоге использовать точную выдачу. [S29](https://arxiv.org/abs/1708.05031) [S35](https://www.tensorflow.org/recommenders/examples/basic_retrieval) | R01, R04, R06 |
| F08 | **Автоэнкодеры**. MultiDAE, MultiVAE, RecVAE | Восстановление профиля по множеству взаимодействий. [S30](https://arxiv.org/abs/1802.05814) [S05](https://recbole.io/docs/user_guide/model_intro.html) | R01, R02, R23 |
| F09 | **Графовая и самоконтролируемая фильтрация**. NGCF, LightGCN, SGL | Граф пользователь–объект строится только по обучению. SGL добавляет контрастное обучение. [S31](https://arxiv.org/abs/2002.02126) [S05](https://recbole.io/docs/user_guide/model_intro.html) | R01, R02, R14, R15, R23 |
| F10 | **Генерация профиля и состязательное обучение**. DiffRec, IRGAN | Два разных механизма. Оценивать раздельно, протокол генерации и вычислительный бюджет фиксировать. [S32](https://github.com/yiyanxu/diffrec) [S33](https://arxiv.org/abs/1705.10513) | R01 |
| F11 | **Признаки объектов**. GenreCos, TFIDF-Cos, TextEncoder-Cos | Сходство истории с жанрами, текстом и эмбеддингом. Отдельно указать внешнее предобучение. [S01](https://link.springer.com/book/10.1007/978-1-0716-2197-4) [S53](https://github.com/enoche/mmrec) [S21](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) | R03, R04, R06, R20, R23 |
| F12 | **Демографические профили**. CohortPop, DemoFM | Контроли MAG. Сглаженная популярность по возрастной группе и FM по признакам. Фиксировать доступность и малые группы. [S16](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) [S18](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) [S05](https://recbole.io/docs/user_guide/model_intro.html) | R05 |
| F13 | **Гибриды**. LightFM, CF+CBF, SwitchHybrid | Общие эмбеддинги, смешивание нормированных оценок и переключение по истории. Сравнить с каждой компонентой. [S03](https://arxiv.org/abs/1901.03888) [S39](https://arxiv.org/abs/1507.08439) [S40](https://github.com/lyst/lightfm) | R03, R04, R05, R06, R23 |
| F14 | **Последовательности**. Markov-1, FPMC, GRU4Rec, Caser, SASRec, BERT4Rec, RepeatNet | Переходы, рекуррентные сети, свёртки, внимание и повтор. Ни один метод не видит правую часть тестовой последовательности. [S05](https://recbole.io/docs/user_guide/model_intro.html) [S41](https://arxiv.org/abs/1808.09781) [S42](https://arxiv.org/abs/1904.06690) | R07, R08, R09, R12, R23 |
| F15 | **Генеративная выдача**. TIGER, P5 | Семантические идентификаторы и текстовая генерация. Проверять декодирование, коллизии и неизвестные ID. [S43](https://arxiv.org/pdf/2305.05065) [S44](https://arxiv.org/abs/2203.13366) | R08 |
| F16 | **Анонимные сессии**. SKNN, V-SKNN, NARM, SR-GNN | Соседство сессий, внимание и граф сессии. GRU4Rec также входит в этот блок. [S46](https://github.com/rn5l/session-rec) [S45](https://github.com/CRIPAC-DIG/SR-GNN) [S05](https://recbole.io/docs/user_guide/model_intro.html) | R09 |
| F17 | **Корзины и правила**. PersonalFreq, LastBasket, TIFU-KNN, DREAM, CoVisit, Apriori-Lift | Частота и последняя покупка, модели корзин, редкие совместные покупки. Apriori-Lift ранжирует по правилам, а не по частоте множества. [S14](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/li-2023-next.pdf) [S47](https://github.com/9270123a/A-Next-Basket-Recommendation-Reality-Check) [S48](https://link.springer.com/article/10.1007/s12626-024-00171-5) | R10, R11 |
| F18 | **Контекст и место**. ContextPop, ContextFM, NeuCMFi, GeoPop, STAN | Контекст момента запроса, географические и временные закономерности. [S49](https://github.com/irecsys/DeepCARSKit) [S57](https://arxiv.org/pdf/2102.04095) | R12, X03 |
| F19 | **Знания, ограничения и полезность**. FeasiblePop, CaseKNN, WeightedUtility, RuleFilter | Варианты MAG. Ограничения, похожие случаи и полезность на основе заданных предпочтений. Правила нельзя выводить из целевого ответа. [S04](https://www.cambridge.org/core/books/abs/recommender-systems/knowledgebased-recommendation/91CF8B0D7FA46686E8A044FEF5E12003) [S75](https://arxiv.org/abs/2307.10702) [S25](https://archive.ics.uci.edu/dataset/232/restaurant%2Bconsumer%2Bdata) | R13 |
| F20 | **Внешний граф знаний**. CKE, KGCN, KGAT, RippleNet | Сущности и отношения. Сравнить с графом взаимодействий без внешних рёбер. [S50](https://github.com/xiangwang1223/knowledge_graph_attention_network/blob/master/Data/README.md) [S05](https://recbole.io/docs/user_guide/model_intro.html) | R14 |
| F21 | **Социальная фильтрация**. SocialMF, TrustSVD | Вклад доверия сверх пользовательских оценок. [S52](https://github.com/guoguibing/librec) [S51](https://guoguibing.github.io/librec/datasets.html) | X02 |
| F22 | **Несколько модальностей**. VBPR, MMGCN, FREEDOM | Визуальные и текстовые признаки. Провести сравнение с одной модальностью и без контента. [S53](https://github.com/enoche/mmrec) [S54](https://github.com/enoche/FREEDOM) | R15 |
| F23 | **Разные виды событий**. MBGCN, AllEvents-BPR | Покупка как цель. Объединение предшествующих действий — контроль MAG. [S55](https://github.com/tsinghua-fib-lab/MBGCN) | R16 |
| F24 | **Перенос между доменами**. CMF, EMCDR, CoNet | Общая факторизация, отображение эмбеддингов и нейронный перенос. Контроль обучается только в целевом домене. [S56](https://github.com/RUCAIBox/RecBole-CDR) | R17 |
| F25 | **Коллективный выбор**. MeanGroup, LeastMisery, GroupIM | Средний и минимальный индивидуальные баллы одной модели против модели группы. [S58](https://github.com/CrowdDynamicsLab/GroupIM) [S01](https://link.springer.com/book/10.1007/978-1-0716-2197-4) | R18 |
| F26 | **Диалоговые рекомендации**. MentionKNN, KBRD, KGSF | Ранжировать по предыдущим репликам. MentionKNN использует только упомянутые ранее допустимые объекты для построения профиля. [S59](https://github.com/RUCAIBox/CRSLab) | R19 |
| F27 | **Ранжирование показанных новостей**. PastCTR, NRMS, NAML, LSTUR, LambdaMART | Сглаженный CTR за прошлое, модели новостей и обучение ранжированию по группам показов. [S63](https://aclanthology.org/2020.acl-main.331.pdf) [S64](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/) [S61](https://msnews.github.io/) | R20 |
| F28 | **Переранжирование и разнообразие**. OriginalOrder, MMR, LongTail-xQuAD | Один и тот же исходный список. Измерить потерю точности, разнообразие и охват непопулярных объектов. [S73](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf) [S74](https://arxiv.org/abs/1901.07555) | R21 |
| F29 | **Продолжение плейлиста**. PlaylistKNN, TrackCooccur | Соседи по плейлистам и совместная встречаемость треков. Отдельно оценивать каждый тип подсказки. [S72](https://arxiv.org/abs/1810.01520) | R22 |
| F30 | **Прогноз явных оценок**. GlobalMean, Bias, UserKNN-Means, ItemKNN-Means, SlopeOne, CoClustering, BiasedMF, SVD++, NMF, BPMF, GC-MC | Смещения, соседство, разности, совместная кластеризация, факторизация и графовое заполнение матрицы. [S36](https://surprise.readthedocs.io/en/stable/prediction_algorithms_package.html) [S37](https://www.cs.toronto.edu/~rsalakhu/papers/bpmf.pdf) [S38](https://arxiv.org/abs/1706.02263) | R23, X01, X02, X03, X04, X06 |
| F31 | **Многокритериальные оценки**. IndNeuMF, MONeuMF | Предсказание нескольких аспектов. Для общей ошибки предсказывать итоговую оценку, не подавая целевые аспекты на вход. [S60](https://github.com/irecsys/MCRecKit) | X04 |
| F32 | **Вероятность клика**. PriorCTR, LR, FM, FFM, Wide&Deep, DeepFM, DCN-V2, AutoInt, LightGBM | Линейные, факторизационные, нейросетевые и древесные модели табличных признаков. [S05](https://recbole.io/docs/user_guide/model_intro.html) [S65](https://github.com/reczoo/FuxiCTR/blob/main/README.md) | X03, X05 |
| F33 | **Смещение наблюдений**. IPS-MF, MF-Naive | Факторизация с поправкой на вероятность наблюдения и без неё. Уточнить способ получения вероятностей. [S71](https://github.com/usaito/unbiased-pairwise-rec/blob/master/README.md) | X06 |
| F34 | **Политики выбора действий**. UniformPolicy, GreedyPolicy, SoftmaxPolicy, LinUCB | Случайный выбор, эксплуатация, стохастическая политика и контекстный бандит. Оценщики IPW и DR не являются рекомендателями. [S69](https://arxiv.org/abs/1003.0146) [S66](https://github.com/st-tech/zr-obp/blob/master/docs/about.rst) [S68](https://zr-obp.readthedocs.io/en/latest/estimators.html) | X07, X08 |
| F35 | **Долгосрочное управление**. MyopicPolicy, DDPG | Сравнение краткосрочной и долгосрочной оптимизации в одном симуляторе. [S70](https://github.com/Applied-Machine-Learning-Lab/KuaiSim/blob/main/README.md) | X08 |

## 4. Матрица предлагаемых сравнений

Каждая строка задаёт отдельный вопрос. Для каждого профиля данных внутри строки рассматриваются все указанные методы, включая контроли. Возможность выполнить ячейку подтверждается на M02. Для связи со старыми идентификаторами алгоритмов из черновика для смежных задач используется префикс X.

### История, контент и холодный старт

| Код и задача | Профили | Контрольные методы | Другие методы | Метрики |
|---|---|---|---|---|
| R01 · Новые объекты по истории | ML1, ML20, AB, OR, GO | MostPopular, ItemKNN, iALS, BPR-MF | Random, RecentPop, UserKNN, ItemKNN-BM25, AsymKNN, KMeans-Pop, KMeans-UserKNN, P3α, RP3β, SLIM, EASE, PureSVD, NeuMF, Two-Tower, MultiDAE, MultiVAE, RecVAE, NGCF, LightGCN, SGL, DiffRec, IRGAN | nDCG@10, Recall@10 |
| R02 · Статическое восстановление связей | LF, KA, KL, KY | MostPopular, ItemKNN, BPR-MF | iALS, EASE, RP3β, MultiVAE, LightGCN | nDCG@10, Recall@10 |
| R03 · Содержание и гибриды для кино | ML1, ML20 | MostPopular, ItemKNN, BPR-MF | GenreCos, TFIDF-Cos, LightFM, CF+CBF, SwitchHybrid | nDCG@10, Recall@10 |
| R04 · Текст товара и гибриды | AB, AS, AZ | MostPopular, ItemKNN, BPR-MF | TFIDF-Cos, TextEncoder-Cos, LightFM, CF+CBF, Two-Tower | nDCG@10, Recall@10 |
| R05 · Новый пользователь | ML100, ML1 | MostPopular, Random | CohortPop, DemoFM, LightFM | nDCG@10, Recall@10 |
| R06 · Новый объект | ML1, ML20 | Random, MostPopular | GenreCos, LightFM, SwitchHybrid, Two-Tower | nDCG@10, Recall@10 |

**R01**. Пользователь на границе t. Полный каталог известных системе объектов минус вся история. Цель — новые положительные объекты за окно. Для оценок предложен порог 4/5, для покупок и посещений — факт события. [S07](https://arxiv.org/pdf/2203.01155) [S08](https://arxiv.org/abs/1905.01395) [S09](https://arxiv.org/abs/1907.06902)

**R02**. Скрытые связи на одном фиксированном разбиении. Внешний граф отключён. У LF зафиксировать маску. Для KGAT взять сплит поставщика с отдельной внутренней валидацией. [S50](https://github.com/xiangwang1223/knowledge_graph_attention_network/blob/master/Data/README.md) [S23](https://grouplens.org/datasets/hetrec-2011/)

**R03**. Повторно использовать запросы R01. Жанры и название, известные на t. Сравнить вклад метаданных отключением этих признаков. [S16](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) [S17](https://files.grouplens.org/datasets/movielens/ml-20m-README.html) [S39](https://arxiv.org/abs/1507.08439)

**R04**. Условия R01. Название, категории и описание из допустимого снимка. Если время полей неизвестно, выделить статический протокол. Для AB повторно использовать R01 только при совпадении условий. [S22](https://amazon-reviews-2023.github.io/index.html) [S21](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) [S35](https://www.tensorflow.org/recommenders/examples/basic_retrieval)

**R05**. Полностью отделить пользователей. Первая рекомендация без истории, известны только допустимые поля профиля. Все модели оценивают один и тот же обучающий каталог. [S18](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) [S16](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) [S39](https://arxiv.org/abs/1507.08439)

**R06**. Статический контроль. Скрыть объекты целиком из обучения и подать их признаки. Ранжировать только скрытые объекты для известных пользователей. У MostPopular все частоты равны, разрешить ничьи независимо от меток. [S39](https://arxiv.org/abs/1507.08439) [S16](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) [S17](https://files.grouplens.org/datasets/movielens/ml-20m-README.html)

### Порядок, корзины и место

| Код и задача | Профили | Контрольные методы | Другие методы | Метрики |
|---|---|---|---|---|
| R07 · Следующий объект по истории | ML1, AB, AS, AT | MostPopular, ItemKNN, Markov-1, BPR-MF | FPMC, GRU4Rec, Caser, SASRec, BERT4Rec, RepeatNet | nDCG@10, HR@10, MRR@10 |
| R08 · Генерация следующего ID | AB, AS, AT | MostPopular, ItemKNN, SASRec | TIGER, P5 | nDCG@10, HR@10, доля валидных ID |
| R09 · Следующий клик в сессии | YC, DG | MostPopular, ItemKNN, Markov-1 | SKNN, V-SKNN, NARM, SR-GNN, GRU4Rec, SASRec | MRR@20, HR@20, nDCG@10 |
| R10 · Следующая корзина | OR, TF, IC | MostPopular, PersonalFreq, LastBasket | ItemKNN, TIFU-KNN, DREAM | Recall@10, nDCG@10, Recall отдельно для новых и повторных |
| R11 · Дополнение текущей корзины | OR, TF, IC | MostPopular, ItemKNN | CoVisit, Apriori-Lift | Recall@10, nDCG@10 |
| R12 · Следующее место | NY, TK, GO | MostPopular, Markov-1, SASRec | ContextPop, GeoPop, STAN | nDCG@10, HR@10 |

**R07**. Префикс пользователя до события. Цель — следующий объект, включая повторы. Полный известный каталог. Фиксировать веса пользователей и правило для совпадающего времени. Не рассекать одновременные события. [S41](https://arxiv.org/abs/1808.09781) [S42](https://arxiv.org/abs/1904.06690) [S05](https://recbole.io/docs/user_guide/model_intro.html)

**R08**. Использовать тестовые префиксы R07. Сравнить топ выдачи в одном допустимом каталоге. Учитывать стоимость декодирования. Пустые позиции остаются промахами. Выделить внешние данные и предобучение. [S43](https://arxiv.org/pdf/2305.05065) [S44](https://arxiv.org/abs/2203.13366)

**R09**. Анонимный префикс и следующий клик. Сохранять повторы. Обучение и тест разделить по завершённым сессиям. Одинаковая длина доступного префикса для всех. [S45](https://github.com/CRIPAC-DIG/SR-GNN) [S46](https://github.com/rn5l/session-rec)

**R10**. Ранжировать товары до заказа. Цель — весь следующий заказ без дублей. Не исключать известные товары. Если есть только относительный порядок, вести отдельный отчёт. [S14](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/li-2023-next.pdf) [S47](https://github.com/9270123a/A-Next-Basket-Recommendation-Reality-Check)

**R11**. Скрыть часть позиций одной тестовой корзины одинаковой маской для всех. Исключить видимые позиции. Совместные покупки считать по завершённым обучающим заказам. [S48](https://link.springer.com/article/10.1007/s12626-024-00171-5) [S19](https://archive.ics.uci.edu/dataset/502/online%2Bretail%2Bii)

**R12**. Префикс траектории. Для пространственного контекста использовать последнее известное место. Исключить точные координаты и момент будущего посещения из входа. Зафиксировать адаптацию STAN. [S57](https://arxiv.org/pdf/2102.04095) [S20](https://snap.stanford.edu/data/loc-gowalla.html)

### Специальные входы и группы

| Код и задача | Профили | Контрольные методы | Другие методы | Метрики |
|---|---|---|---|---|
| R13 · Заданные ограничения и полезность | UR | FeasiblePop, MostPopular | RuleFilter, CaseKNN, WeightedUtility | Нарушения, доля выполнимых запросов, nDCG@10 на размеченных парах |
| R14 · Внешние знания | KA, KL, KY | MostPopular, BPR-MF, LightGCN | CKE, KGCN, KGAT, RippleNet | nDCG@10, Recall@10 |
| R15 · Изображение и текст | MB, MS | MostPopular, BPR-MF, LightGCN | VBPR, MMGCN, FREEDOM | nDCG@10, Recall@10 |
| R16 · Несколько видов обратной связи | TM | MostPopular, BPR-MF | AllEvents-BPR, MBGCN | nDCG@10, Recall@10 |
| R17 · Междоменный перенос | CD, DC | MostPopular, BPR-MF | CMF, EMCDR, CoNet | nDCG@10, Recall@10 |
| R18 · Рекомендации группе | WE | MostPopular, MeanGroup | LeastMisery, GroupIM | nDCG@10, Recall@10 |

**R13**. Общие явные ограничения и пул доступных ресторанов. MostPopular без фильтра — диагностика нарушений. Для прямого сравнения использовать один фильтр и ранжировать оценённые допустимые пары. У RuleFilter фиксированный порядок ничьих. [S04](https://www.cambridge.org/core/books/abs/recommender-systems/knowledgebased-recommendation/91CF8B0D7FA46686E8A044FEF5E12003) [S25](https://archive.ics.uci.edu/dataset/232/restaurant%2Bconsumer%2Bdata) [S75](https://arxiv.org/abs/2307.10702)

**R14**. Маска и кандидаты R02. Контроль без графа знаний. Во всех моделях выровнять ID, зафиксировать правила работы с отсутствующими сущностями. [S50](https://github.com/xiangwang1223/knowledge_graph_attention_network/blob/master/Data/README.md) [S05](https://recbole.io/docs/user_guide/model_intro.html)

**R15**. Статический сплит. Одинаковые ID и доступные модальности. Отдельно указать стоимость извлечения внешних признаков и модели без них. [S53](https://github.com/enoche/mmrec) [S54](https://github.com/enoche/FREEDOM)

**R16**. Одна и та же целевая покупка. Контроль видит только покупки. Проверить, что будущие вспомогательные события исключены, иначе не допускать к временному тесту. [S55](https://github.com/tsinghua-fib-lab/MBGCN)

**R17**. Один и тот же пользователь в двух категориях. Контроль видит только целевую историю. Для каждого направления общая граница времени. Проверять дубли товаров и отсутствие пересечения целевых событий. [S56](https://github.com/RUCAIBox/RecBole-CDR) [S21](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html)

**R18**. Единица — группа. Общая модель индивидуальных предпочтений и одинаковая шкала оценок для агрегаторов. Оценивать групповые посещения, отдельно проверять зависимость групп с общими участниками. [S58](https://github.com/CrowdDynamicsLab/GroupIM)

### Диалог, показы и общая проверка

| Код и задача | Профили | Контрольные методы | Другие методы | Метрики |
|---|---|---|---|---|
| R19 · Диалоговая выдача | RD | MostPopular, MentionKNN | KBRD, KGSF | Recall@10, nDCG@10 |
| R20 · Новости внутри показа | MI | Random, PastCTR | TFIDF-Cos, NRMS, NAML, LSTUR, LambdaMART | nDCG@10, MRR, AUC по показам |
| R21 · Переранжирование готового списка | ML1, ML20 | OriginalOrder | MMR, LongTail-xQuAD | nDCG@10, разнообразие, охват длинного хвоста |
| R22 · Продолжение плейлиста | MP | MostPopular, ItemKNN | PlaylistKNN, TrackCooccur | R-precision, nDCG, clicks по правилам выбранного выпуска |
| R23 · Разные семейства на одной задаче | ML1, ML20 | MostPopular, ItemKNN, iALS, BPR-MF | EASE, LightGCN, MultiVAE, BiasedMF, SVD++, SASRec, GenreCos, LightFM | nDCG@10, Recall@10, p95 |

**R19**. Вход — реплики до ответа рекомендателя. Цель — рекомендованные в ответе фильмы. Удалить подсказки из будущего. Не смешивать с оценкой естественности текста. [S59](https://github.com/RUCAIBox/CRSLab)

**R20**. Каждый показ — своя группа. Все ранжируют исходный список. CTR и обучаемые признаки строить только из прошлого. Не использовать позицию из целевого списка как признак. [S61](https://msnews.github.io/) [S62](https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md) [S63](https://aclanthology.org/2020.acl-main.331.pdf) [S64](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/)

**R21**. Всем передать один Top-100 от ItemKNN из R01. Проверить потолок Recall@100, зафиксировать сходство по жанрам и границу хвоста по train. Измерить добавочную задержку и полный путь. [S73](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf) [S74](https://arxiv.org/abs/1901.07555)

**R22**. Плейлисты служат профилями. Один тип начальной подсказки на сравнение. Скрытые треки не входят в признаки. Отдельно проверить право доступа и доступность меток. [S72](https://arxiv.org/abs/1810.01520)

**R23**. Строго те же запросы и цели R01. Рейтинговые методы сортируют по предсказанной оценке. SASRec оценивает кандидатов один раз на t без обновления тестовой историей. Отметить разницу входов и переотобрать параметры по ранжированию на валидации. [S36](https://surprise.readthedocs.io/en/stable/prediction_algorithms_package.html) [S41](https://arxiv.org/abs/1808.09781) [S39](https://arxiv.org/abs/1507.08439)

### Смежные задачи с отдельными шкалами

| Код и задача | Профили | Контрольные методы | Другие методы | Метрики |
|---|---|---|---|---|
| X01 · Прогноз явного рейтинга | ML100, ML1, ML20 | GlobalMean, Bias, BiasedMF | UserKNN-Means, ItemKNN-Means, SlopeOne, CoClustering, SVD++, NMF, BPMF, GC-MC | RMSE, MAE |
| X02 · Социальное доверие | CI, EP | Bias, BiasedMF, SVD++ | SocialMF, TrustSVD | RMSE, MAE |
| X03 · Прогноз оценки с контекстом | DP, TR | Bias, BiasedMF, FM | ContextFM, NeuCMFi | RMSE, MAE |
| X04 · Многокритериальный прогноз | YM, OT | Bias, BiasedMF | IndNeuMF, MONeuMF | RMSE общей оценки, MAE по аспектам |
| X05 · Клик по объявлению | CR, AV | PriorCTR, LR | FM, FFM, Wide&Deep, DeepFM, DCN-V2, AutoInt, LightGBM | LogLoss, ROC-AUC |
| X06 · Смещение наблюдаемых оценок | CO, Y3 | Bias, MF-Naive | IPS-MF | MSE на случайной контрольной части, MAE |
| X07 · Оценка политики по журналу | OB | UniformPolicy, GreedyPolicy | SoftmaxPolicy, LinUCB | Ожидаемая награда, интервал, эффективный размер выборки |
| X08 · Долгосрочное вознаграждение | KS | UniformPolicy, MyopicPolicy | DDPG | Накопленная награда, длина сессии |

**X01**. Предсказывать только наблюдаемые отложенные оценки. Сохранять исходную шкалу, задать обработку неизвестных ID. Баллы сопоставимы внутри одной шкалы и маски. [S36](https://surprise.readthedocs.io/en/stable/prediction_algorithms_package.html) [S37](https://www.cs.toronto.edu/~rsalakhu/papers/bpmf.pdf) [S38](https://arxiv.org/abs/1706.02263)

**X02**. Общие пары с оценками и замороженный граф. При отсутствии дат рёбер ограничить вывод статическим восстановлением оценок. [S52](https://github.com/guoguibing/librec) [S51](https://guoguibing.github.io/librec/datasets.html)

**X03**. Одинаковые наблюдения. FM без контекста и FM с контекстом измеряют его вклад. Исключить события после оценки. [S49](https://github.com/irecsys/DeepCARSKit)

**X04**. Аспекты объекта в тесте скрыты. Сравнить общий прогноз с методом по общей оценке. Ошибки аспектов оценивать только для моделей, которые их возвращают. [S60](https://github.com/irecsys/MCRecKit)

**X05**. Каждая строка — один показ. Использовать фиксированные размеченные части исходного набора. Один словарь и правило редких значений из train. Сохранять долю классов и порядок времени при наличии. [S65](https://github.com/reczoo/FuxiCTR/blob/main/README.md) [S06](https://recbole.io/dataset_list.html)

**X06**. Оценивать на независимо собранной случайной части. Не использовать её для подбора вероятностей и порогов. Проверить поддержку и экстремальные веса. [S71](https://github.com/usaito/unbiased-pairwise-rec/blob/master/README.md)

**X07**. Одна позиция и кампания. Обучить и заморозить политики до оценки. Для детерминированной LinUCB оценивать зафиксированное правило. IPW, SNIPW и DR — оценщики. Проверить поддержку и независимость обучения модели отклика. [S66](https://github.com/st-tech/zr-obp/blob/master/docs/about.rst) [S67](https://arxiv.org/abs/2008.07146) [S68](https://zr-obp.readthedocs.io/en/latest/estimators.html) [S69](https://arxiv.org/abs/1003.0146)

**X08**. Зафиксировать симулятор, вознаграждение, дисконт, множество действий, начальные состояния и seeds. Одни и те же сценарии. Не переносить выводы на реальную аудиторию без дополнительной проверки. [S70](https://github.com/Applied-Machine-Learning-Lab/KuaiSim/blob/main/README.md)

## 5. Наборы данных и требования к допуску

Код обозначает конкретный профиль. Например, CD и DC используют две одинаковые категории в разных направлениях переноса. Версию, ссылку на разрешённый дистрибутив и контрольные суммы требуется фиксировать отдельно.

| Код | Кандидат | Условия и проверка | Источники |
|---|---|---|---|
| ML1 | MovieLens 1M | Оценки, время, жанры, возрастные группы. Время оценки не равно времени просмотра. Проверить активность на границах. | [S16](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) |
| ML20 | MovieLens 20M | Оценки и жанры. Теги только из доступного прошлого. Не подмешивать агрегаты будущего. | [S17](https://files.grouplens.org/datasets/movielens/ml-20m-README.html) |
| ML100 | MovieLens 100K | Малый контроль с оценками и демографией. Не выдавать ещё один MovieLens за независимый домен. | [S18](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) |
| OR | UCI Online Retail II | Покупка по счёту. Проверить пропуски ID, отмены, возвраты, дубли строк и служебные товары. Не использовать будущий возврат как признак. | [S19](https://archive.ics.uci.edu/dataset/502/online%2Bretail%2Bii) |
| GO | Gowalla, исходный SNAP | Посещения с координатами и временем. Различать посещение нового места и повтор. Не путать с готовой матрицей LightGCN. | [S20](https://snap.stanford.edu/data/loc-gowalla.html) |
| AB | Amazon Beauty, 2014 | Отзывы и метаданные. Для временного протокола брать исходные записи. Версия 5-core требует отдельной проверки фильтрации. | [S21](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) [S43](https://arxiv.org/pdf/2305.05065) |
| AS | Amazon Sports and Outdoors, 2014 | Вторая категория тех же данных. Совпадающие отметки времени не сортировать по целевому ID. | [S21](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) [S43](https://arxiv.org/pdf/2305.05065) |
| AT | Amazon Toys and Games, 2014 | Третья категория для проверки последовательной и генеративной выдачи. Не смешивать с релизом 2023. | [S21](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) [S43](https://arxiv.org/pdf/2305.05065) |
| AZ | Amazon Reviews 2023, All_Beauty | Другой релиз и словарь ID. Из контента исключить рейтинги, число отзывов, будущие отзывы и динамические агрегаты. | [S22](https://amazon-reviews-2023.github.io/index.html) |
| LF | HetRec 2011 Last.FM | Пользователь–артист и счётчик прослушиваний. Статическое скрытие связей. Не приписывать агрегату дату события. | [S23](https://grouplens.org/datasets/hetrec-2011/) [S06](https://recbole.io/dataset_list.html) |
| YC | YOOCHOOSE, RecSys 2015 | Клики сессий. Зафиксировать полный выпуск или долю обучающих сессий. Сессии делить целиком. | [S45](https://github.com/CRIPAC-DIG/SR-GNN) [S46](https://github.com/rn5l/session-rec) |
| DG | Diginetica, CIKM Cup 2016 | Клики сессий. Проверить восстановление порядка из даты и смещения события. | [S45](https://github.com/CRIPAC-DIG/SR-GNN) [S06](https://recbole.io/dataset_list.html) |
| TF | Ta-Feng | Покупки. Проверить определение корзины по клиенту и дате. Не создавать порядок товаров внутри корзины. | [S47](https://github.com/9270123a/A-Next-Basket-Recommendation-Reality-Check) [S06](https://recbole.io/dataset_list.html) |
| IC | Instacart Market Basket Analysis | Последовательность заказов по пользователю. Использовать заказы с метками, различать локальный номер и мировое время. | [S47](https://github.com/9270123a/A-Next-Basket-Recommendation-Reality-Check) |
| NY | Foursquare NYC | Метки времени, места и координаты. Проверить часовой пояс. Положение назначения нельзя подать на вход. | [S06](https://recbole.io/dataset_list.html) [S57](https://arxiv.org/pdf/2102.04095) |
| TK | Foursquare Tokyo | Отдельная городская выборка. Не переносить идентификаторы мест из NYC. | [S06](https://recbole.io/dataset_list.html) [S57](https://arxiv.org/pdf/2102.04095) |
| UR | UCI Restaurant & Consumer | Оценки, свойства ресторанов и предпочтения. Нет готовой разметки обязательности всех ограничений. | [S25](https://archive.ics.uci.edu/dataset/232/restaurant%2Bconsumer%2Bdata) |
| KA | Amazon-Book, пакет KGAT | Связи объектов с графом и готовые разбиения. Удалять рёбра, кодирующие тестовую метку. | [S50](https://github.com/xiangwang1223/knowledge_graph_attention_network/blob/master/Data/README.md) |
| KL | Last-FM, пакет KGAT | Проверить соответствие ID артиста и сущности. Не объединять со статической таблицей HetRec. | [S50](https://github.com/xiangwang1223/knowledge_graph_attention_network/blob/master/Data/README.md) |
| KY | Yelp2018, пакет KGAT | Граф и взаимодействия пакета. Временная валидность снимка не предполагается. | [S50](https://github.com/xiangwang1223/knowledge_graph_attention_network/blob/master/Data/README.md) |
| MB | Amazon Baby, пакет FREEDOM | Готовые векторы. Проверить источник, порядок соответствия объектам и лицензию. | [S54](https://github.com/enoche/FREEDOM) [S53](https://github.com/enoche/mmrec) |
| MS | Amazon Sports, пакет FREEDOM | Зафиксировать именно обработанный выпуск. Независимость от AS не предполагается. | [S54](https://github.com/enoche/FREEDOM) [S53](https://github.com/enoche/mmrec) |
| TM | Tmall, пакет MBGCN | Типы действий и целевая покупка. Проверить доступность времени вспомогательных событий и границы сплита. | [S55](https://github.com/tsinghua-fib-lab/MBGCN) |
| CD | Amazon 2014, Beauty → Sports | Одинаковые исходные reviewerID, раздельные каталоги. Проверить долю совпадений, минимальную мощность и предысторию. | [S21](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) [S56](https://github.com/RUCAIBox/RecBole-CDR) |
| DC | Amazon 2014, Sports → Beauty | Обратное направление переноса. Это связанный эксперимент, а не новый домен. | [S21](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) [S56](https://github.com/RUCAIBox/RecBole-CDR) |
| WE | Weeplaces, пакет GroupIM | Членство в группах и групповые цели. Исключить перенос тестовой групповой отметки в профиль участника. | [S58](https://github.com/CrowdDynamicsLab/GroupIM) |
| RD | ReDial, пакет CRSLab | Реплики и ID фильмов. Требуется приписать рекомендации нужному участнику диалога. | [S59](https://github.com/RUCAIBox/CRSLab) |
| MI | MIND-small | Показы и история кликов. Только train и dev. Внутреннюю валидацию выделить из train и сохранить dev как локальный закрытый тест. | [S61](https://msnews.github.io/) [S62](https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md) |
| MP | Spotify Million Playlist Dataset, 2018 | Плейлисты и треки. Сначала подтвердить право доступа к соответствующему выпуску. Отложить при отсутствии доступа. | [S72](https://arxiv.org/abs/1810.01520) |
| CI | Ciao, версия LibRec | Оценки и ориентированные связи доверия. Зафиксировать выпуск, отличать от CiaoDVD. | [S51](https://guoguibing.github.io/librec/datasets.html) |
| EP | Epinions 665K, версия LibRec | Оценки и доверие. Проверить пересечение ID и момент формирования графа. | [S51](https://guoguibing.github.io/librec/datasets.html) |
| DP | DePaulMovie, DeepCARSKit | Контекст оценки фильма. Использовать только признаки, доступные до оценки. | [S49](https://github.com/irecsys/DeepCARSKit) |
| TR | TripAdvisor, DeepCARSKit | Контекстные оценки. Проверить единицы измерения и доступность полей при прогнозе. | [S49](https://github.com/irecsys/DeepCARSKit) |
| YM | Yahoo!Movies, MCRecKit | Общая оценка и аспекты. Проверить кодирование и пропуски. | [S60](https://github.com/irecsys/MCRecKit) |
| OT | OpenTable, MCRecKit | Оценки по нескольким критериям. Не спутать с контекстом или ограничениями пользователя. | [S60](https://github.com/irecsys/MCRecKit) |
| CR | Criteo Display Advertising Challenge | Строка показа и клик. Зафиксировать конкретный сплит и схему признаков. Не восстанавливать искусственные списки. | [S06](https://recbole.io/dataset_list.html) [S65](https://github.com/reczoo/FuxiCTR/blob/main/README.md) |
| AV | Avazu CTR Prediction | Показы и клики. Проверить время, повторяющиеся ID, частотные признаки и тестовые метки. | [S06](https://recbole.io/dataset_list.html) [S65](https://github.com/reczoo/FuxiCTR/blob/main/README.md) |
| CO | Coat | Смещённое наблюдение и отдельная случайная разметка. Уточнить допустимые данные для оценки вероятности наблюдения. | [S71](https://github.com/usaito/unbiased-pairwise-rec/blob/master/README.md) |
| Y3 | Yahoo! R3 | Разделить случайно запрошенные и самостоятельно выставленные оценки. Проверить доступ к Webscope. | [S71](https://github.com/usaito/unbiased-pairwise-rec/blob/master/README.md) |
| OB | Open Bandit Dataset | Политика журналирования, позиция, награда и вероятность выбора. Фиксировать одну кампанию и позицию на сравнение. | [S66](https://github.com/st-tech/zr-obp/blob/master/docs/about.rst) [S67](https://arxiv.org/abs/2008.07146) |
| KS | KuaiSim на KuaiRand | Проверить конфигурацию среды, действия, модель отклика и веса симулятора. Вывод ограничить этой симуляцией. | [S70](https://github.com/Applied-Machine-Learning-Lab/KuaiSim/blob/main/README.md) |

## 6. Протокол расчёта и отчётности

### Единица эксперимента

Ключ прямого сравнения содержит задачу, контрольную сумму выпуска, преобразование сигнала, разбиение, доступную историю, запросы, ответы, кандидатов, K, обработку повторов, версию оценщика и правило усреднения. Для сравнения алгоритмов добавить режим признаков. Для измерения скорости добавить аппаратную платформу, число потоков, размер пакета, прогрев и режим кеширования. Прямые пары сравнивать только после проверки ключа. Записи в реестре до такой проверки имеют статус UNVERIFIED.

- **Время.** При наличии надёжных дат задать общие внутри набора границы train, validation и test. Гипотезу об окне 30 дней проверять на предтестовых периодах по числу доступных запросов, доле возвратов и стабильности оценок. Для каждого набора заморозить правило до открытия теста. Проверить жизнеспособность всех временных срезов MovieLens. Статические маски, относительный порядок заказов и фиксированные разбиения поставщика помечать отдельно. Разные способы разбиения могут менять порядок методов даже при одинаковых данных и метриках (S11). Сведения о будущих взаимодействиях искажают временной прогноз (S12).
- **Сигнал.** У MovieLens все уже оценённые фильмы известны, в том числе низко оценённые. Для R01 предлагать как цель оценки 4 и 5. У Amazon отдельно определить отношение к звёздам и не называть отзыв покупкой. У розницы заранее задать обработку идентификаторов, отмен и возвратов. У посещений отличать новый объект от повтора.
- **Кандидаты.** Для R01 брать весь допустимый каталог, известный до t. В R07, R09 и R10 повторы возможны. В R20 использовать только список показа. Для каждого запроса хранить отпечатки кандидатов и целевых ID. Группу допустимых пользователей определяет один независимый оценщик. Пропущенная моделью выдача не удаляет пользователя. При отсутствии релевантных объектов считать и показывать долю таких запросов отдельно. Предложение для Recall и nDCG — усреднять по запросам с непустой целью. Для равных баллов использовать зафиксированную общую перестановку ID, независимую от меток. Выборка отрицательных примеров способна изменить порядок методов (S13). Результат прогноза корзины зависит от вклада повторов (S14).
- **Метрики.** Для бинарной релевантности DCG@K = Σ relⱼ / log₂(j+1), nDCG@K = DCG@K / IDCG@K, Recall@K = число различных найденных целей / число целей. Правило IDCG должно учитывать min(K, число целей). Дубликаты и недопустимые ID не дают дополнительного выигрыша. Для одного целевого объекта HR@K и Recall@K совпадают. Для MRR@K промах даёт ноль. Пустая выдача при непустой цели даёт ноль. Авария всей пробы имеет отдельный статус без числовой метрики.
- **Выборка.** Для повторных запросов одного человека сначала усреднить по пользователю, затем по пользователям. Если ID неизвестен, использовать сессию. Для MIND отдельно воспроизвести агрегацию по показам. У групп с пересекающимися участниками и графов дополнительно оценить зависимость наблюдений. Не считать каждый клик независимым.
- **Параметры.** Отбирать на validation, для R23 по качеству ранжирования. Зафиксировать правило выбора при ничьей. Для систем с затратным предобучением отдельно показывать дополнительную стоимость и доступ к внешним данным. Не переносить настройки из статьи с другим разбиением как оптимальные.
- **Ресурсы.** Для каждой реализации фиксировать время обработки, настройки, обучения и индексации, p50 и p95 запроса, производительность на фиксированном пакете, пиковые RSS и VRAM, размер модели. Публиковать CPU и GPU в отдельных таблицах. Синхронизировать GPU при замере. Различать оценку кандидатов и полную выдачу с фильтрами и Top-K.
- **Проверка выполнимости.** Для EASE одна плотная матрица размера I × I в float64 требует 8 I² байт. При I = 100 000 это около 74,5 ГиБ без временных матриц. Если бюджет превышен, сохранить RESOURCE_LIMIT. Прореживание каталога только для EASE сделало бы результат несопоставимым. Для уменьшенного среза повторить все сравниваемые методы.
- **Лимиты AutoResearch.** Учитывать затраты настройки, валидации, переобучения, итоговой проверки и повторов раздельно. Число попыток и машинное время — разные ресурсы. Выбор между равным числом проб и равным временем зафиксировать заранее. В фиксированной серии контроллер не меняет матрицу после наблюдения результатов. Адаптивные идеи идут отдельной серией с собственной валидацией. Доступ поискового процесса к тесту исключить.

### Сводка без ложного общего рейтинга

Для одного набора d и пары методов A, B на одинаковых запросах считать среднюю парную разность Δd = среднее по единицам наблюдения от m(A) − m(B). Для ошибок, где меньше лучше, обратить знак. Представить исходные величины, интервал и число наблюдений. Ускорение считать отношением времени B к времени A в одинаковых условиях, с указанием обеих метрик качества. На почти нулевом базовом качестве относительный прирост неустойчив.

**Пример расчёта, не результат MAG.** Пусть по одной задаче на двух разных наборах Δ равно +0,030 и −0,010. Тогда средняя разность с равным весом двух наборов равна +0,010. По доменам наблюдается смена знака. Утверждение, что метод везде лучше, противоречит второму результату.

1. Внутри задачи для каждой пары публиковать список общих наборов, разности и число побед, практически эквивалентных результатов и поражений. Порог практической эквивалентности и критерий неопределённости задать до теста. Отсутствие статистической значимости само по себе не доказывает эквивалентность.
2. Для общего ранга использовать одинаковую полную подматрицу методов и наборов. Работы S07–S10 обосновывают проверку простых контролей и чувствительности к выбору данных. Сначала объединять связанные выпуски внутри домена по объявленным весам. Не считать ML1 и ML20 двумя независимыми подтверждениями эффекта. При неполном покрытии оставить попарные таблицы с числом совместных задач и причинами пропусков.
3. Для первичной гипотезы заранее выбрать конечное семейство контрастов, единицу ресэмплинга, направление теста, минимально важное различие и коррекцию множественных проверок. Предложение — парный бутстрэп по пользователям для R01, поправка Холма к заранее определённым p-значениям. Не интерпретировать отдельные 95%-интервалы как одновременные. Нестабильность по времени и инициализациям показать отдельно.
4. На каждой сопоставимой выборке определить границу Парето по качеству, времени обучения, p95 и памяти. Указать бюджет и условия, при которых меняется выбор. Не переносить результат эмулятора на реальную аудиторию.

## 7. Что изменить в черновике INIT

| Пункт | Предложенная правка | Проверяемый результат |
|---|---|---|
| D01–D04, M01–M02 | Сохранить исходную цель. Начать с карты методов, данных и режимов. Четыре исходных метода сохранить как часть панели. Для каждой группы обосновать выбор представителей. Если возможно, взять как минимум два разных механизма или варианта. | У каждой группы есть задача, контроль, данные и источник. Пробелы и ограничения перечислены. |
| D05–D07 | Разделить глобальное время, статическое скрытие, префиксы и готовые показы. Подбирать K и целевое событие по задаче. | Все методы внутри прямого сравнения используют одни запросы и один оценщик. |
| D08, H1–H4 | Заменить шесть фиксированных проверок предварительно объявленными контрастами. Проверять эффект персонализации по отдельным методам и доменам. | Определены первичные и разведочные сравнения. Размер исследования обоснован до раскрытия теста. |
| D09–D10 | Учитывать все стадии и фактическую доступность ресурсов. | Отдельные парные результаты, область допустимых затрат и границы Парето. |
| D11–D13, AC08 | Заменить «все восемь пар» реестром утверждённых ячеек. Статус каждой обязателен. | В знаменателе остаются все утверждённые ячейки. Ошибка и нехватка памяти не считаются успехом. START и STOP согласуются отдельно. |
| D14–D21, AR-INIT | Предложить контроллеру неизменяемую матрицу с запретом исполнения до согласования. Продолжить хранить историю проб и контрольные суммы. | Проверки AR01–AR07 дополнить проверкой ключей сравнения, несовместимых входов, причин исключения и отсутствия повторного счёта. |

**Порядок работ для согласования.** На M01 проверить классификацию и реестр. На M02 для каждой группы найти исходную статью и независимое воспроизведение, уточнить версию и лицензию, проверить входные поля, долю доступных целей и ресурсы. На M03 заморозить матрицу, контрасты, контрольные суммы, условия и бюджеты. На M04 после разрешения проверить оценщик на контрольных данных, затем провести пилот. На M05 исполнить согласованные блоки. На M06 выпустить отчёт с ограничениями и комплектом воспроизведения.

Предлагаемая очередность пилота — общий пример R23 на ML1, другой домен R01 на OR, проверка повторов R10 на тех же заказах и отдельная сессия R09 на DG. Это проверка инфраструктуры. Охват остальных групп остаётся в плане. Если какая-либо ячейка не может быть выполнена, отразить причину и отдельно согласовать замену.

**Открытые решения.** Утвердить границы основной части R01–R23 и роль дополнительных X01–X08. Выбрать обязательные контрасты, допустимые признаки, конкретные выпуски, порядок проверки доступа и вычислительный бюджет после оценки оборудования. Направление AR-INIT и расширение охвата уже заданы. D01–D21 и этот вариант классификации не получают статуса «утверждено» автоматически.

## 8. Источники и пределы проверки

Проведён целевой обзор на 24.12.2026. Поиск по научным статьям, arXiv, сайтам поставщиков, репозиториям авторов и документации библиотек. Начальные запросы касались классификации, оценивания, влияния разбиений и выбора данных. Затем проверялись конкретные модели и наборы. Публикации и документация нужны для разных целей. Наличие модели в библиотеке подтверждает существование реализации, но не её тождество оригиналу, совместимость с каждым набором или качество. Ссылки на arXiv ведут к версиям авторов. Этот обзор не устанавливает исчерпывающую полноту литературы. Запросы для воспроизведения поиска включены в JSON.

Доступность загрузок не проверена. В частности, JKU прямо сообщает о прекращении распространения LFM-1b из-за лицензии. Этот набор не включён в экспериментальную матрицу. В LF предлагается отдельная задача для HetRec Last.FM. У MIND-small нет выделенного набора test. Для локального протокола требуется заранее закрыть dev для итоговой проверки. Метки и кандидаты из готовых пакетов нельзя автоматически переносить в другие блоки.

| Код | Тип | Материал |
|---|---|---|
| S01 | Справочник | [Recommender Systems Handbook, 3-е изд.](https://link.springer.com/book/10.1007/978-1-0716-2197-4) |
| S02 | Обзор | [Datasets for recommender systems. Выбор по домену, сигналу и времени](https://link.springer.com/article/10.1007/s10844-026-01068-1) |
| S03 | Обзор, arXiv | [Hybrid Recommender Systems. Систематический обзор](https://arxiv.org/abs/1901.03888) |
| S04 | Учебник | [Knowledge-based recommendation. Глава 4](https://www.cambridge.org/core/books/abs/recommender-systems/knowledgebased-recommendation/91CF8B0D7FA46686E8A044FEF5E12003) |
| S05 | Документация | [RecBole 1.2.1. Каталог моделей по задачам](https://recbole.io/docs/user_guide/model_intro.html) |
| S06 | Документация | [RecBole. Каталог наборов данных](https://recbole.io/dataset_list.html) |
| S07 | Исследование, arXiv | [Top-N Recommendation Algorithms. Сравнение классических и новых моделей](https://arxiv.org/pdf/2203.01155) |
| S08 | Исследование, arXiv | [Rendle и др. Сложность оценки базовых алгоритмов](https://arxiv.org/abs/1905.01395) |
| S09 | Исследование, arXiv | [Ferrari Dacrema и др. Воспроизведение результатов нейросетевых методов](https://arxiv.org/abs/1907.06902) |
| S10 | Исследование, arXiv | [From Variability to Stability. Изменчивость результатов между наборами](https://arxiv.org/abs/2402.09766) |
| S11 | Исследование, arXiv | [Meng и др. Влияние разбиения на порядок методов](https://arxiv.org/abs/2007.13237) |
| S12 | Исследование, arXiv | [Ji и др. Утечка будущих взаимодействий](https://arxiv.org/abs/2010.11060) |
| S13 | Публикация IJCAI | [Krichene и Rendle. Последствия выборки отрицательных примеров](https://www.ijcai.org/proceedings/2021/0651.pdf) |
| S14 | Публикация | [Li и др. A Next Basket Recommendation Reality Check](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/li-2023-next.pdf) |
| S15 | Исследование, arXiv | [BARS. Разные задачи открытого бенчмаркинга](https://arxiv.org/abs/2205.09626) |
| S16 | Поставщик | [GroupLens. MovieLens 1M](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) |
| S17 | Поставщик | [GroupLens. MovieLens 20M](https://files.grouplens.org/datasets/movielens/ml-20m-README.html) |
| S18 | Поставщик | [GroupLens. MovieLens 100K](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) |
| S19 | Поставщик | [UCI. Online Retail II](https://archive.ics.uci.edu/dataset/502/online%2Bretail%2Bii) |
| S20 | Поставщик | [Stanford SNAP. Исходные посещения Gowalla](https://snap.stanford.edu/data/loc-gowalla.html) |
| S21 | Поставщик | [UCSD. Amazon Product Data до июля 2014 года](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) |
| S22 | Поставщик | [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/index.html) |
| S23 | Поставщик | [GroupLens. HetRec 2011](https://grouplens.org/datasets/hetrec-2011/) |
| S24 | Поставщик | [JKU. LFM-1b. Загрузка закрыта](https://www.cp.jku.at/datasets/LFM-1b/) |
| S25 | Поставщик | [UCI. Restaurant & consumer data](https://archive.ics.uci.edu/dataset/232/restaurant%2Bconsumer%2Bdata) |
| S26 | Реализация | [Implicit. ALS, BPR и варианты item–item](https://github.com/benfred/implicit) |
| S27 | Статья, arXiv | [Rendle и др. BPR](https://arxiv.org/abs/1205.2618) |
| S28 | Статья, arXiv | [Steck. EASE](https://arxiv.org/abs/1905.03375) |
| S29 | Статья, arXiv | [He и др. Neural Collaborative Filtering](https://arxiv.org/abs/1708.05031) |
| S30 | Статья, arXiv | [Liang и др. Вариационные автоэнкодеры](https://arxiv.org/abs/1802.05814) |
| S31 | Статья, arXiv | [He и др. LightGCN](https://arxiv.org/abs/2002.02126) |
| S32 | Реализация | [DiffRec. Обработка и наборы](https://github.com/yiyanxu/diffrec) |
| S33 | Статья, arXiv | [IRGAN. Состязательное обучение](https://arxiv.org/abs/1705.10513) |
| S34 | Публикация | [Пример кластерной коллаборативной фильтрации на основе k-means](https://www.inderscience.com/info/inarticle.php?artid=90866) |
| S35 | Пример реализации | [TensorFlow Recommenders. Двухбашенная модель на MovieLens](https://www.tensorflow.org/recommenders/examples/basic_retrieval) |
| S36 | Документация | [Surprise. Предсказание оценок](https://surprise.readthedocs.io/en/stable/prediction_algorithms_package.html) |
| S37 | Публикация | [Salakhutdinov и Mnih. Bayesian Probabilistic Matrix Factorization](https://www.cs.toronto.edu/~rsalakhu/papers/bpmf.pdf) |
| S38 | Статья, arXiv | [Graph Convolutional Matrix Completion](https://arxiv.org/abs/1706.02263) |
| S39 | Статья, arXiv | [Kula. Гибридная факторизация в условиях холодного старта](https://arxiv.org/abs/1507.08439) |
| S40 | Реализация | [LightFM. Признаки пользователей и объектов](https://github.com/lyst/lightfm) |
| S41 | Статья, arXiv | [Kang и McAuley. SASRec](https://arxiv.org/abs/1808.09781) |
| S42 | Статья, arXiv | [BERT4Rec](https://arxiv.org/abs/1904.06690) |
| S43 | Статья, arXiv | [Rajput и др. TIGER. Раздел об Amazon 2014](https://arxiv.org/pdf/2305.05065) |
| S44 | Статья, arXiv | [Geng и др. P5](https://arxiv.org/abs/2203.13366) |
| S45 | Реализация | [SR-GNN. YOOCHOOSE и Diginetica](https://github.com/CRIPAC-DIG/SR-GNN) |
| S46 | Реализация | [Session-rec. Сессионные методы](https://github.com/rn5l/session-rec) |
| S47 | Реализация | [A Next Basket Recommendation Reality Check. Данные и код](https://github.com/9270123a/A-Next-Basket-Recommendation-Reality-Check) |
| S48 | Публикация | [Правила ассоциации и совместные покупки](https://link.springer.com/article/10.1007/s12626-024-00171-5) |
| S49 | Реализация | [DeepCARSKit. Контекст и DePaulMovie](https://github.com/irecsys/DeepCARSKit) |
| S50 | Реализация | [KGAT. Подготовленные данные и графы](https://github.com/xiangwang1223/knowledge_graph_attention_network/blob/master/Data/README.md) |
| S51 | Каталог | [LibRec. Ciao, Epinions и связи доверия](https://guoguibing.github.io/librec/datasets.html) |
| S52 | Реализация | [LibRec. Методы с доверием](https://github.com/guoguibing/librec) |
| S53 | Реализация | [MMRec. Мультимодальные модели](https://github.com/enoche/mmrec) |
| S54 | Реализация | [FREEDOM. Подготовленные категории товаров](https://github.com/enoche/FREEDOM) |
| S55 | Реализация | [MBGCN. Tmall](https://github.com/tsinghua-fib-lab/MBGCN) |
| S56 | Реализация | [RecBole-CDR. Общие пользователи и перенос](https://github.com/RUCAIBox/RecBole-CDR) |
| S57 | Статья, arXiv | [STAN. Прогноз следующего места](https://arxiv.org/pdf/2102.04095) |
| S58 | Реализация | [GroupIM. Weeplaces](https://github.com/CrowdDynamicsLab/GroupIM) |
| S59 | Реализация | [CRSLab. Диалоговые системы](https://github.com/RUCAIBox/CRSLab) |
| S60 | Реализация | [MCRecKit. Несколько критериев](https://github.com/irecsys/MCRecKit) |
| S61 | Поставщик | [Microsoft. MIND и протокол оценки](https://msnews.github.io/) |
| S62 | Поставщик | [Microsoft. Разбиения MIND и MIND-small](https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md) |
| S63 | Публикация ACL | [Wu и др. MIND и новостные модели](https://aclanthology.org/2020.acl-main.331.pdf) |
| S64 | Публикация | [Microsoft Research. LambdaMART](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/) |
| S65 | Реализация | [FuxiCTR. Сравнение моделей клика](https://github.com/reczoo/FuxiCTR/blob/main/README.md) |
| S66 | Поставщик | [Open Bandit Dataset. Кампании и поведенческие политики](https://github.com/st-tech/zr-obp/blob/master/docs/about.rst) |
| S67 | Статья, arXiv | [Saito и др. Open Bandit Dataset and Pipeline](https://arxiv.org/abs/2008.07146) |
| S68 | Документация | [OBP. IPW, SNIPW и DR](https://zr-obp.readthedocs.io/en/latest/estimators.html) |
| S69 | Статья, arXiv | [Li и др. Контекстный бандит и LinUCB](https://arxiv.org/abs/1003.0146) |
| S70 | Реализация | [KuaiSim. Симулятор и DDPG](https://github.com/Applied-Machine-Learning-Lab/KuaiSim/blob/main/README.md) |
| S71 | Реализация | [Saito. Yahoo! R3, Coat и обучение с поправкой на отбор](https://github.com/usaito/unbiased-pairwise-rec/blob/master/README.md) |
| S72 | Исследование, arXiv | [RecSys Challenge 2018. Продолжение плейлистов](https://arxiv.org/abs/1810.01520) |
| S73 | Публикация | [Carbonell и Goldstein. Исходный подход MMR](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf) |
| S74 | Статья, arXiv | [Переранжирование для снижения перекоса популярности](https://arxiv.org/abs/1901.07555) |
| S75 | Статья, arXiv | [Пример рекомендаций по ограничениям](https://arxiv.org/abs/2307.10702) |

