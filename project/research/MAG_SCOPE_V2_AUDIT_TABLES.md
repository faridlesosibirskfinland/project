# MAG · Приложение к независимому аудиту V2
24.12.2026 · Предложение. Исполнение запрещено.
Вход SHA-256 `370725f8f1aff533059bd266c85c6953fb65583f3a76e9edcb67755e8a765868`. Структура и флаги совпали с описанием. 538 ячеек, 2927 возможных неупорядоченных пар внутри блоков до проверки сопоставимости. Уникальных пар профиль–обозначение 454. Повторных вхождений сверх первого 84. В одной задаче встречаются 99 обозначений. Только X охватывает F21, F31, F32, F33, F34, F35.
## 1. Задачи и границы прямого сравнения
A — имеется естественный единый тест при выполнении условий. B — нужны варианты входов или отдельные режимы. C — требуется разрешить существенное препятствие хотя бы для части сравнения. Буква характеризует постановку. Все ячейки остаются UNVERIFIED.
|Задача|Режим|Ячеек|Условия допуска и риск|
|---|---|---|---|
|R01|B|130|Разделить бинарную историю и динамику. RecentPop требует времени, Random является контролем. Уточнить нормировку и веса iALS, objective Two-Tower, вариант IRGAN. Указать долю новых целей вне каталога.|
|R02|A|32|Реконструкция, без причинных и временных выводов. Нужна маска гарантированно известных вершин. Готовые тестовые связи нельзя использовать в графе или при negative sampling.|
|R03|B|16|TFIDF по названию и жанрам не равен анализу описания. Определить компоненты CF+CBF. Сравнить с каждой по отдельности. SwitchHybrid может не переключаться при отсечении холодных пользователей.|
|R04|B|24|Для переноса из R01 проверить снимок текста и отсутствие самих целевых отзывов. Задать версию энкодера и время предобучения. Без дат только отдельная статическая задача.|
|R05|B|10|Отключить ненаблюдавшиеся identity embeddings. Для DemoFM убрать ID нового пользователя. Зафиксировать словарь групп и режим неизвестного профиля. Разделить вклад возраста и популярности.|
|R06|B|12|MostPopular при полностью скрытых объектах превращается в порядок ничьих. Не считать вторым независимым контролем при совпадении Random. SwitchHybrid может стать чистой CBF. Нужен энкодер объектов без обученного ID.|
|R07|B|40|Для пакетных оценок с одинаковым временем нет однозначной следующей позиции. Исключить неоднозначные переходы с отчётом потерь или выделить next-set. Повторяемость проверить до включения RepeatNet.|
|R08|B|15|Семантические ID TIGER обучать без теста. P5 ограничить одной задачей и допустимым словарём. Общий K, бюджет декодирования, обработка коллизий. Разделить влияние контента и генерации.|
|R09|A|18|Удалить идентификацию по будущим кликам. Для SASRec определить анонимный режим, одинаковое усечение истории. Зафиксировать вес длинных сессий.|
|R10|A|18|Отделить повторные цели от новых. У LastBasket задать порядок товаров и заполнение коротких списков. Разделить достижимую и полную корзину, указать долю неизвестных товаров.|
|R11|A|12|Задать закон маски, минимальную корзину, поддержку и агрегацию правил. CoVisit может совпасть с ненормированным ItemKNN. Сравнить формулы.|
|R12|B|18|У STAN проверить использование времени целевого события. Выделить вариант с заданным временем запроса или модификацию без него. Общая задача следующего места не даёт знать время прибытия.|
|R13|C|5|Вынести MostPopular без фильтра из соревнования по качеству. Разделить проверку ограничений и порядок допустимых объектов. Нет эталона обязательности правил. При малом числе размеченных кандидатов K=10 может исчерпать пул.|
|R14|B|21|Контроль с отключёнными связями в одной архитектуре необходим для атрибуции эффекта. Разрешить общий OOV для отсутствующих сущностей. Источник рёбер проверять отдельно.|
|R15|B|12|Для VBPR уточнить visual-only или конкатенацию признаков. Для каждого многомодального метода добавить отключение каждой модальности. Отдельно оценить стоимость внешних эмбеддингов.|
|R16|C|4|Без времени нельзя доказать предшествование просмотров покупке. Требовать версию с временными метками или отдельно согласовать статическую задачу.|
|R17|B|10|Только пользователи с известным прошлым к срезу. Отдельно перенос с нулевой и ненулевой целевой историей. Для нулевой истории BPR требует явного запасного правила.|
|R18|B|4|По одним членствам сравнивать агрегаторы общего скорера. Строить группы без целевого чекина. При пересечении участников учитывать зависимость либо ограничиться описанием.|
|R19|B|4|Определить разметку предложений в ответе, исключить простые упоминания, сохранить контекст до ответа. Не трактовать факт предложения как принятие фильма.|
|R20|B|7|Ранжировать внутри показа. Сравнить NAML с доступными полями без недоступного тела новости. PastCTR вычислять на строго предшествующих показах. Определить обработку групп одного класса и MRR с несколькими кликами.|
|R21|A|6|Фиксировать исходный список и достижимый потолок. Выбрать функцию разнообразия и порог хвоста. Считать также nDCG с полным знаменателем, а не только среди попавших в пул.|
|R22|C|4|Канал выдачи данных закрыт. В режиме только названия все ID-контроли лишены начальных треков. Добавить текстовый контроль, отдельно скрывать продолжение и случайные треки.|
|R23|B|24|Системное сравнение допустимо. Развести оценки, бинарные входы, время и признаки. Для BiasedMF и SVD++ запретить произвольное округление оценок до ранжирования. Совпадающие результаты R01 не считать повторным свидетельством.|
|X01|C|33|Проверить шкалу рейтингов и реализацию GC-MC с многоклассовой реконструкцией. Одноимённый implicit GCMC не годится автоматически. Указать клиппинг прогнозов и холодные ID.|
|X02|B|10|Доверие направленное. Не выводить причинную пользу социальной связи по статическому графу. Добавить контроль той же модели без доверия.|
|X03|B|10|FM должен предсказывать рейтинг, не вероятность клика. Зафиксировать регрессионную потерю. Исключить контекст, известный только после события.|
|X04|A|8|Для общей оценки единая шкала и маска. Сравнение аспектов только на общей подвыборке между моделями с соответствующим выходом.|
|X05|A|18|LogLoss и AUC по размеченным строкам. Без групп показов не строить nDCG. Нужны единые правила пропусков, хеширования и калибровки.|
|X06|C|6|S71 посвящён implicit pairwise. Для MSE нужен IPS для рейтингов, общий базовый MF, известная или отдельно оценённая вероятность наблюдения и анализ чувствительности. Случайный тест оставить закрытым.|
|X07|C|4|Лог одной позиции допускает оценку замороженного правила при поддержке и корректных вероятностях. Проверить влияние других позиций. Не оценивать по нему траекторию обучения LinUCB.|
|X08|B|3|Для DDPG задать отображение непрерывного действия в список. Уравнять множество действий, горизонты, бюджет взаимодействий и сценарии. Общий симулятор ограничивает перенос вывода.|

## 2. Профили
Коды S отсылают к §8 исходной V2. Дополнительные ссылки приведены в конце. Проверка описаний не подтверждает выдачу файлов, разрешение на использование и качество конкретной версии.
|Профиль|Основание V2|Применимость и обязательная проверка|
|---|---|---|
|ML1|S16|Оценки и жанры подходят для кино. ML20 не источник демографии. Проверить набор пользователей на временной границе и массовые оценки. Общая платформа, возможное пересечение. [movie]|
|ML20|S17|Оценки и жанры подходят для кино. ML20 не источник демографии. Проверить набор пользователей на временной границе и массовые оценки. Общая платформа, возможное пересечение. [movie]|
|ML100|S18|Оценки и жанры подходят для кино. ML20 не источник демографии. Проверить набор пользователей на временной границе и массовые оценки. Общая платформа, возможное пересечение. [movie]|
|OR|S19|Счёт задаёт естественную корзину. Исключить отмену как положительную цель, не отменять прошлое задним числом. Отделить опт от розницы при наличии признака.|
|GO|S20|Время и география подходят для посещений. Высокая кардинальность мест. Заранее измерить долю новых мест вне каталога. [go]|
|AB|S21, S43|Категории отзывов, не покупок. Сравнить сырой и отфильтрованный выпуск раздельно. 5-core по всему будущему влияет на отбор. Перекрытие пользователей и одновременные отзывы. [ab]|
|AS|S21, S43|Категории отзывов, не покупок. Сравнить сырой и отфильтрованный выпуск раздельно. 5-core по всему будущему влияет на отбор. Перекрытие пользователей и одновременные отзывы. [ab]|
|AT|S21, S43|Категории отзывов, не покупок. Сравнить сырой и отфильтрованный выпуск раздельно. 5-core по всему будущему влияет на отбор. Перекрытие пользователей и одновременные отзывы. [ab]|
|AZ|S22|Уточнить parent_asin против asin. Не переносить соответствие ID из 2014. Нужен снимок описания без будущих агрегатов.|
|LF|S23, S06|Счётчики артистов пригодны для статического CF и счётной модели, не для последовательностей. Не подменять LFM-1b.|
|YC|S45, S46|Анонимные клики. Подтвердить первичный выпуск, событие view, границы сессий, единицы смещения DG. Пакет с готовыми последовательностями может потерять глобальные даты. [bs]|
|DG|S45, S06|Анонимные клики. Подтвердить первичный выпуск, событие view, границы сессий, единицы смещения DG. Пакет с готовыми последовательностями может потерять глобальные даты. [bs]|
|TF|S47, S06|При отсутствии номера заказа клиент-день является прокси корзины. Измерить эффект объединения заказов, исключить внутренний порядок.|
|IC|S47|Локальный номер заказа пригоден для следующей корзины. Не назначать единую календарную границу. Использовать только размеченные заказы.|
|NY|S06, S57|Городские траектории. Два среза одной платформы. Проверить часовой пояс, отбор пользователей, временные поля и право использования координат. [stn]|
|TK|S06, S57|Городские траектории. Два среза одной платформы. Проверить часовой пояс, отбор пользователей, временные поля и право использования координат. [stn]|
|UR|S25|Есть профили и оценки ресторанов. Жёсткость ограничений не размечена. Нужна отдельная спецификация синтетических требований. [ur]|
|KA|S50|Пакет KGAT предоставляет три подготовленных графа. Зафиксировать train/test, соответствие ID и происхождение связей. Нельзя приравнивать их к сырым Amazon, Last.fm и Yelp. [kg2]|
|KL|S50|Пакет KGAT предоставляет три подготовленных графа. Зафиксировать train/test, соответствие ID и происхождение связей. Нельзя приравнивать их к сырым Amazon, Last.fm и Yelp. [kg2]|
|KY|S50|Пакет KGAT предоставляет три подготовленных графа. Зафиксировать train/test, соответствие ID и происхождение связей. Нельзя приравнивать их к сырым Amazon, Last.fm и Yelp. [kg2]|
|MB|S54, S53|Пакеты с заранее извлечёнными признаками пригодны для сравнения при одном кодировщике. Проверить покрытие, порядок векторов, возможное пересечение MS и AS. [mm]|
|MS|S54, S53|Пакеты с заранее извлечёнными признаками пригодны для сравнения при одном кодировщике. Проверить покрытие, порядок векторов, возможное пересечение MS и AS. [mm]|
|TM|S55|Код и каталог Tmall существуют. Наличие времён всех типов событий из этого не следует. [tm]|
|CD|S21, S56|Производные AB и AS. Проверить стабильность reviewerID, вести единый учёт пользователей и исключить дубли товаров. Два направления дают связанные оценки. [cd]|
|DC|S21, S56|Производные AB и AS. Проверить стабильность reviewerID, вести единый учёт пользователей и исключить дубли товаров. Два направления дают связанные оценки. [cd]|
|WE|S58|Проверить способ конструирования групп и доступность состава до прогноза. Цель не должна одновременно определять признаки участников. [gp]|
|RD|S59|Диалоги на уровне реплик, разделение по целым диалогам. Проверить разметку предложений и версию внешнего графа. [kbr]|
|MI|S61, S62|MIND-small содержит train и dev. Предложено закрыть dev, отделить валидацию внутри train, проверить порядок времени и повтор пользователей. Локальный результат не равен официальному test. [mi]|
|MP|S72|AIcrowd прямо указывает прекращение загрузки. Локальное право и наличие файлов не подтверждены. Не подменять другой коллекцией автоматически. [mp]|
|CI|S51|Графы доверия и явные рейтинги. Проверить точный выпуск, направления, дубли и пропуски дат. [lib]|
|EP|S51|Графы доверия и явные рейтинги. Проверить точный выпуск, направления, дубли и пропуски дат. [lib]|
|DP|S49|DeepCARSKit указывает оба набора. Проверить смысл каждого контекстного поля на момент предсказания. [dp]|
|TR|S49|DeepCARSKit указывает оба набора. Проверить смысл каждого контекстного поля на момент предсказания. [dp]|
|YM|S60|MCRecKit перечисляет оба набора. Требуется словарь аспектов и проверка независимости целевой общей оценки от признаков. [mc]|
|OT|S60|MCRecKit перечисляет оба набора. Требуется словарь аспектов и проверка независимости целевой общей оценки от признаков. [mc]|
|CR|S06, S65|Табличный CTR. Уточнить конкурсный релиз и доступность меток, исключить скрытый конкурсный test. Для AV проверить временное разделение. [cr]|
|AV|S06, S65|Табличный CTR. Уточнить конкурсный релиз и доступность меток, исключить скрытый конкурсный test. Для AV проверить временное разделение. [cr]|
|CO|S71|Случайная часть годится для проверки на другом механизме отбора. Развести случайный показ и наблюдаемый ответ. Проверить лицензию Webscope и общность пользователей. [ev]|
|Y3|S71|Случайная часть годится для проверки на другом механизме отбора. Развести случайный показ и наблюдаемый ответ. Проверить лицензию Webscope и общность пользователей. [ev]|
|OB|S66, S67|Нужен журнал с корректной склонностью выбора для конкретной позиции и политики. Показать поддержку, эффективный размер и максимальные веса. [obo]|
|KS|S70|Разделить версию KuaiRand, веса отклика и код KuaiSim. Отсутствие хотя бы одного артефакта блокирует воспроизведение. [sim]|

## 3. Реализации по всем обозначениям
A — найден проект авторов или связанный с публикацией репозиторий. L — каталог, библиотека или документированный базовый алгоритм. P — сторонний порт. M — требуется точная спецификация правила MAG или сборка из компонентов. U — найденный материал недостаточен для идентификации нужного варианта. A/L/P не подтверждают совпадение формулы, сплита, зависимостей и лицензии. Наличие ссылки не означает успешный запуск. M и U не означают отсутствия кода в мире.
Числа по обозначениям — {'L': 59, 'A': 17, 'P': 2, 'U': 6, 'M': 38}.
|Группа|Обозначение|Код|Свидетельство|Задачи|
|---|---|---|---|
|F01|Random|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R01, R05, R06, R20|
|F01|MostPopular|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R01, R02, R03, R04, R05, R06, R07, R08, R09, R10, R11, R12, R13, R14, R15, R16, R17, R18, R19, R22, R23|
|F01|RecentPop|M|локальная спецификация|R01|
|F02|UserKNN|L|[r](https://github.com/MaurizioFD/RecSys2019_DeepLearning_Evaluation)|R01|
|F02|ItemKNN|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R01, R02, R03, R04, R07, R08, R09, R10, R11, R22, R23|
|F02|ItemKNN-BM25|L|[nn](https://github.com/benfred/implicit)|R01|
|F02|AsymKNN|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R01|
|F03|KMeans-Pop|M|локальная спецификация|R01|
|F03|KMeans-UserKNN|M|локальная спецификация|R01|
|F04|P3α|L|[r](https://github.com/MaurizioFD/RecSys2019_DeepLearning_Evaluation)|R01|
|F04|RP3β|L|[r](https://github.com/MaurizioFD/RecSys2019_DeepLearning_Evaluation)|R01, R02|
|F05|SLIM|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R01|
|F05|EASE|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R01, R02, R23|
|F06|iALS|L|[nn](https://github.com/benfred/implicit)|R01, R02, R23|
|F06|BPR-MF|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R01, R02, R03, R04, R07, R14, R15, R16, R17, R23|
|F06|PureSVD|L|[r](https://github.com/MaurizioFD/RecSys2019_DeepLearning_Evaluation)|R01|
|F07|NeuMF|A|[ne](https://github.com/hexiangnan/neural_collaborative_filtering)|R01|
|F07|Two-Tower|U|[S35](https://www.tensorflow.org/recommenders/examples/basic_retrieval)|R01, R04, R06|
|F08|MultiDAE|A|[va](https://github.com/dawenl/vae_cf)|R01|
|F08|MultiVAE|A|[va](https://github.com/dawenl/vae_cf)|R01, R02, R23|
|F08|RecVAE|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R01|
|F09|NGCF|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R01|
|F09|LightGCN|A|[lg](https://github.com/kuandeng/LightGCN)|R01, R02, R14, R15, R23|
|F09|SGL|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R01|
|F10|DiffRec|A|[br](https://github.com/yiyanxu/diffrec)|R01|
|F10|IRGAN|A|[ir](https://github.com/geek-ai/irgan)|R01|
|F11|GenreCos|M|локальная спецификация|R03, R06, R23|
|F11|TFIDF-Cos|M|локальная спецификация|R03, R04, R20|
|F11|TextEncoder-Cos|U|[S53](https://github.com/enoche/mmrec)|R04|
|F12|CohortPop|M|локальная спецификация|R05|
|F12|DemoFM|M|локальная спецификация|R05|
|F13|LightFM|A|[lf](https://github.com/lyst/lightfm)|R03, R04, R05, R06, R23|
|F13|CF+CBF|M|локальная спецификация|R03, R04|
|F13|SwitchHybrid|M|локальная спецификация|R03, R06|
|F14|Markov-1|M|локальная спецификация|R07, R09, R12|
|F14|FPMC|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R07|
|F14|GRU4Rec|A|[gr](https://github.com/hidasib/GRU4Rec/blob/master/README.md?plain=1)|R07, R09|
|F14|Caser|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R07|
|F14|SASRec|A|[sa](https://github.com/kang205/SASRec/blob/master/README.md?plain=1)|R07, R08, R09, R12, R23|
|F14|BERT4Rec|A|[bert](https://github.com/FeiSun/BERT4Rec)|R07|
|F14|RepeatNet|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R07|
|F15|TIGER|P|[tig](https://github.com/NonameUntitled/tiger)|R08|
|F15|P5|A|[p5](https://github.com/jeykigung/P5/blob/main/README.md)|R08|
|F16|SKNN|U|[st](https://github.com/rn5l/session-rec)|R09|
|F16|V-SKNN|L|[sn](https://github.com/rn5l/session-rec/blob/master/algorithms/knn/vsknn.py)|R09|
|F16|NARM|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R09|
|F16|SR-GNN|A|[bs](https://github.com/CRIPAC-DIG/SR-GNN)|R09|
|F17|PersonalFreq|M|локальная спецификация|R10|
|F17|LastBasket|M|локальная спецификация|R10|
|F17|TIFU-KNN|A|[tif](https://github.com/HaojiHu/TIFUKNN)|R10|
|F17|DREAM|U|[bas](https://github.com/9270123a/A-Next-Basket-Recommendation-Reality-Check)|R10|
|F17|CoVisit|M|локальная спецификация|R11|
|F17|Apriori-Lift|M|локальная спецификация|R11|
|F18|ContextPop|M|локальная спецификация|R12|
|F18|ContextFM|M|локальная спецификация|X03|
|F18|NeuCMFi|L|[dp](https://github.com/irecsys/DeepCARSKit)|X03|
|F18|GeoPop|M|локальная спецификация|R12|
|F18|STAN|A|[stn](https://github.com/yingtaoluo/Spatial-Temporal-Attention-Network-for-POI-Recommendation/blob/master/README.md)|R12|
|F19|FeasiblePop|M|локальная спецификация|R13|
|F19|CaseKNN|M|локальная спецификация|R13|
|F19|WeightedUtility|M|локальная спецификация|R13|
|F19|RuleFilter|M|локальная спецификация|R13|
|F20|CKE|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R14|
|F20|KGCN|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R14|
|F20|KGAT|A|[kg3](https://github.com/xiangwang1223/knowledge_graph_attention_network)|R14|
|F20|RippleNet|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|R14|
|F21|SocialMF|L|[lib](https://github.com/guoguibing/librec)|X02|
|F21|TrustSVD|L|[lib](https://github.com/guoguibing/librec)|X02|
|F22|VBPR|L|[mm](https://github.com/enoche/MMRec)|R15|
|F22|MMGCN|L|[mm](https://github.com/enoche/MMRec)|R15|
|F22|FREEDOM|L|[mm](https://github.com/enoche/MMRec)|R15|
|F23|MBGCN|A|[tm](https://github.com/tsinghua-fib-lab/MBGCN)|R16|
|F23|AllEvents-BPR|M|локальная спецификация|R16|
|F24|CMF|L|[cd](https://github.com/RUCAIBox/RecBole-CDR)|R17|
|F24|EMCDR|L|[cd](https://github.com/RUCAIBox/RecBole-CDR)|R17|
|F24|CoNet|L|[cd](https://github.com/RUCAIBox/RecBole-CDR)|R17|
|F25|MeanGroup|M|локальная спецификация|R18|
|F25|LeastMisery|M|локальная спецификация|R18|
|F25|GroupIM|A|[gp](https://github.com/CrowdDynamicsLab/GroupIM)|R18|
|F26|MentionKNN|M|локальная спецификация|R19|
|F26|KBRD|L|[kbr](https://github.com/RUCAIBox/CRSLab)|R19|
|F26|KGSF|L|[kbr](https://github.com/RUCAIBox/CRSLab)|R19|
|F27|PastCTR|M|локальная спецификация|R20|
|F27|NRMS|L|[lt](https://github.com/recommenders-team/recommenders/blob/main/examples/00_quick_start/README.md)|R20|
|F27|NAML|L|[lt](https://github.com/recommenders-team/recommenders/blob/main/examples/00_quick_start/README.md)|R20|
|F27|LSTUR|L|[lt](https://github.com/recommenders-team/recommenders/blob/main/examples/00_quick_start/README.md)|R20|
|F27|LambdaMART|L|[gb](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html)|R20|
|F28|OriginalOrder|M|локальная спецификация|R21|
|F28|MMR|M|локальная спецификация|R21|
|F28|LongTail-xQuAD|M|локальная спецификация|R21|
|F29|PlaylistKNN|M|локальная спецификация|R22|
|F29|TrackCooccur|M|локальная спецификация|R22|
|F30|GlobalMean|M|локальная спецификация|X01|
|F30|Bias|L|[su](https://surprise.readthedocs.io/en/stable/prediction_algorithms_package.html)|X01, X02, X03, X04, X06|
|F30|UserKNN-Means|L|[su](https://surprise.readthedocs.io/en/stable/prediction_algorithms_package.html)|X01|
|F30|ItemKNN-Means|L|[su](https://surprise.readthedocs.io/en/stable/prediction_algorithms_package.html)|X01|
|F30|SlopeOne|L|[su](https://surprise.readthedocs.io/en/stable/prediction_algorithms_package.html)|X01|
|F30|CoClustering|L|[su](https://surprise.readthedocs.io/en/stable/prediction_algorithms_package.html)|X01|
|F30|BiasedMF|L|[su](https://surprise.readthedocs.io/en/stable/prediction_algorithms_package.html)|R23, X01, X02, X03, X04|
|F30|SVD++|L|[su](https://surprise.readthedocs.io/en/stable/prediction_algorithms_package.html)|R23, X01, X02|
|F30|NMF|L|[su](https://surprise.readthedocs.io/en/stable/prediction_algorithms_package.html)|X01|
|F30|BPMF|P|[bpm2](https://github.com/LoryPack/BPMF)|X01|
|F30|GC-MC|U|[rb](https://recbole.io/docs/user_guide/model_intro.html)|X01|
|F31|IndNeuMF|L|[mc](https://github.com/irecsys/MCRecKit)|X04|
|F31|MONeuMF|L|[mc](https://github.com/irecsys/MCRecKit)|X04|
|F32|PriorCTR|M|локальная спецификация|X05|
|F32|LR|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|X05|
|F32|FM|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|X03, X05|
|F32|FFM|L|[cr](https://github.com/recsearch/FuxiCTR)|X05|
|F32|Wide&Deep|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|X05|
|F32|DeepFM|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|X05|
|F32|DCN-V2|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|X05|
|F32|AutoInt|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|X05|
|F32|LightGBM|L|[rb](https://recbole.io/docs/user_guide/model_intro.html)|X05|
|F33|IPS-MF|U|[co](https://github.com/usaito/unbiased-pairwise-rec)|X06|
|F33|MF-Naive|M|локальная спецификация|X06|
|F34|UniformPolicy|M|локальная спецификация|X07, X08|
|F34|GreedyPolicy|M|локальная спецификация|X07|
|F34|SoftmaxPolicy|M|локальная спецификация|X07|
|F34|LinUCB|L|[band](https://zr-obp.readthedocs.io/en/latest/_autosummary/obp.policy.linear.html)|X07|
|F35|MyopicPolicy|M|локальная спецификация|X08|
|F35|DDPG|L|[sim](https://github.com/Applied-Machine-Learning-Lab/KuaiSim)|X08|

## 4. Повторное использование
Общие обозначения не гарантируют одинаковую конфигурацию.
|Блоки|Профиль|Общие обозначения|
|---|---|---|
|R01/R03|ML1|BPR-MF, ItemKNN, MostPopular|
|R01/R05|ML1|MostPopular, Random|
|R01/R06|ML1|MostPopular, Random, Two-Tower|
|R01/R07|ML1|BPR-MF, ItemKNN, MostPopular|
|R01/R23|ML1|BPR-MF, EASE, ItemKNN, LightGCN, MostPopular, MultiVAE, iALS|
|R01/R03|ML20|BPR-MF, ItemKNN, MostPopular|
|R01/R06|ML20|MostPopular, Random, Two-Tower|
|R01/R23|ML20|BPR-MF, EASE, ItemKNN, LightGCN, MostPopular, MultiVAE, iALS|
|R01/R04|AB|BPR-MF, ItemKNN, MostPopular, Two-Tower|
|R01/R07|AB|BPR-MF, ItemKNN, MostPopular|
|R01/R08|AB|ItemKNN, MostPopular|
|R01/R10|OR|ItemKNN, MostPopular|
|R01/R11|OR|ItemKNN, MostPopular|
|R01/R12|GO|MostPopular|
|R02/R14|KA|BPR-MF, LightGCN, MostPopular|
|R02/R14|KL|BPR-MF, LightGCN, MostPopular|
|R02/R14|KY|BPR-MF, LightGCN, MostPopular|
|R03/R05|ML1|LightFM, MostPopular|
|R03/R06|ML1|GenreCos, LightFM, MostPopular, SwitchHybrid|
|R03/R07|ML1|BPR-MF, ItemKNN, MostPopular|
|R03/R23|ML1|BPR-MF, GenreCos, ItemKNN, LightFM, MostPopular|
|R03/R06|ML20|GenreCos, LightFM, MostPopular, SwitchHybrid|
|R03/R23|ML20|BPR-MF, GenreCos, ItemKNN, LightFM, MostPopular|
|R04/R07|AB|BPR-MF, ItemKNN, MostPopular|
|R04/R08|AB|ItemKNN, MostPopular|
|R04/R07|AS|BPR-MF, ItemKNN, MostPopular|
|R04/R08|AS|ItemKNN, MostPopular|
|R05/R06|ML1|LightFM, MostPopular, Random|
|R05/R07|ML1|MostPopular|
|R05/R23|ML1|LightFM, MostPopular|
|R06/R07|ML1|MostPopular|
|R06/R23|ML1|GenreCos, LightFM, MostPopular|
|R06/R23|ML20|GenreCos, LightFM, MostPopular|
|R07/R23|ML1|BPR-MF, ItemKNN, MostPopular, SASRec|
|R07/R08|AB|ItemKNN, MostPopular, SASRec|
|R07/R08|AS|ItemKNN, MostPopular, SASRec|
|R07/R08|AT|ItemKNN, MostPopular, SASRec|
|R10/R11|OR|ItemKNN, MostPopular|
|R10/R11|TF|ItemKNN, MostPopular|
|R10/R11|IC|ItemKNN, MostPopular|
|R23/X01|ML1|BiasedMF, SVD++|
|R23/X01|ML20|BiasedMF, SVD++|

## 5. Арифметические сценарии
Один массив float64. Размер каталога до временного среза неизвестен. Числа задают сценарии, а не измерения.
|I|ГиБ|
|---|---|
|3900|0.113|
|27278|5.544|
|32768|8.000|
|100000|74.506|
|259204|500.580|

## 6. Указатель дополнительных источников
- [sur](https://link.springer.com/book/10.1007/978-1-0716-2197-4)
- [rb](https://recbole.io/docs/user_guide/model_intro.html)
- [su](https://surprise.readthedocs.io/en/stable/prediction_algorithms_package.html)
- [cr](https://github.com/recsearch/FuxiCTR)
- [mm](https://github.com/enoche/MMRec)
- [cd](https://github.com/RUCAIBox/RecBole-CDR)
- [dp](https://github.com/irecsys/DeepCARSKit)
- [mc](https://github.com/irecsys/MCRecKit)
- [tm](https://github.com/tsinghua-fib-lab/MBGCN)
- [st](https://github.com/rn5l/session-rec)
- [p5](https://github.com/jeykigung/P5/blob/main/README.md)
- [go](https://snap.stanford.edu/data/loc-Gowalla.html)
- [ur](https://archive.ics.uci.edu/dataset/232/restaurant%2Bconsumer%2Bdata)
- [kg2](https://github.com/xiangwang1223/knowledge_graph_attention_network/blob/master/Data/README.md?plain=1)
- [mi](https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md?plain=1)
- [mp](https://www.aicrowd.com/challenges/spotify-million-playlist-dataset-challenge)
- [tig](https://github.com/NonameUntitled/tiger)
- [ab](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html)
- [bundle](https://github.com/cjx0525/BGCN)
- [recip](https://github.com/zhengbw0324/ReSeq)
- [r](https://github.com/MaurizioFD/RecSys2019_DeepLearning_Evaluation)
- [lf](https://github.com/lyst/lightfm)
- [co](https://github.com/usaito/unbiased-pairwise-rec)
- [bas](https://github.com/9270123a/A-Next-Basket-Recommendation-Reality-Check)
- [lt](https://github.com/recommenders-team/recommenders/blob/main/examples/00_quick_start/README.md)
- [sn](https://github.com/rn5l/session-rec/blob/master/algorithms/knn/vsknn.py)
- [sim](https://github.com/Applied-Machine-Learning-Lab/KuaiSim)
- [kbr](https://github.com/RUCAIBox/CRSLab)
- [gp](https://github.com/CrowdDynamicsLab/GroupIM)
- [nn](https://github.com/benfred/implicit)
- [obo](https://github.com/st-tech/zr-obp)
- [stn](https://github.com/yingtaoluo/Spatial-Temporal-Attention-Network-for-POI-Recommendation/blob/master/README.md)
- [cm](https://github.com/RUCAIBox/CRRS)
- [lib](https://github.com/guoguibing/librec)
- [band](https://zr-obp.readthedocs.io/en/latest/_autosummary/obp.policy.linear.html)
- [ev](https://proceedings.mlr.press/v48/schnabel16.pdf#page=2)
- [br](https://github.com/yiyanxu/diffrec)
- [bs](https://github.com/CRIPAC-DIG/SR-GNN)
- [movie](https://files.grouplens.org/datasets/movielens/ml-20m-README.html)
- [ap](https://arxiv.org/abs/1709.05135)
- [ll](https://github.com/RUCAIBox/LLMRank)
- [field](https://github.com/chongminggao/KuaiRand/blob/main/README.md)
- [gr](https://github.com/hidasib/GRU4Rec/blob/master/README.md?plain=1)
- [ne](https://github.com/hexiangnan/neural_collaborative_filtering)
- [lg](https://github.com/kuandeng/LightGCN)
- [va](https://github.com/dawenl/vae_cf)
- [sa](https://github.com/kang205/SASRec/blob/master/README.md?plain=1)
- [tif](https://github.com/HaojiHu/TIFUKNN)
- [ir](https://github.com/geek-ai/irgan)
- [h](https://github.com/JiachengLi1995/TiSASRec)
- [pm](https://arxiv.org/abs/1311.1704)
- [d](https://cornac.readthedocs.io/en/v2.3.0/_modules/cornac/models/ctr/recom_ctr.html)
- [c](https://github.com/david-cortes/hpfrec/blob/master/README.md)
- [em](https://arxiv.org/abs/1603.04259)
- [e](https://github.com/mjugo/StreamingRec)
- [rps](https://github.com/gtshs2/Autorec)
- [srv](https://arxiv.org/abs/2010.11060)
- [ltm](https://arxiv.org/abs/2309.11723)
- [bert](https://github.com/FeiSun/BERT4Rec)
- [gb](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html)
- [bpm2](https://github.com/LoryPack/BPMF)
- [kg3](https://github.com/xiangwang1223/knowledge_graph_attention_network)
