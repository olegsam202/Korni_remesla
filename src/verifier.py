import re

from src.config import (
    WORD_ALIASES,
    STOP_WORDS,
    DOMAIN_KEYWORDS,
    MIN_RELEVANCE,
    SAFETY_RULES,
    PROHIBITION_MARKERS,
    KNOWN_TOOLS,
    QUANTITY_MARKERS,
    MIN_COVERAGE,
    CONFIDENCE_CONFIG,
)

def normalize_text(text: str) -> str:
    """
    Нормализует текст, удаляя лишние пробелы и приводя его к нижнему регистру.
    Также заменяет символы "ё" на "е" и различные виды тире на стандартное тире.

    Args:
        text: исходный текст

    Returns:
        нормализованный текст
    """
    text = (
        " ".join(text.split())
        .lower()
        .replace("ё", "е")
        .replace("–", "-")
        .replace("—", "-")
    )
    return text


def normalize_words(text: str) -> str:
    """
    Нормализует текст согласно словарю синонимов, заменяя его на стандартную форму.

    Args:
        text: исходный текст
    
    Returns:
        нормализованный текст
    """
    text = normalize_text(text)

    alias_pairs = [
        (alias, canonical)
        for canonical, aliases in WORD_ALIASES.items() 
        for alias in aliases
    ]
    sorted_alias_pairs = sorted(alias_pairs, key=lambda x: len(x[0]), reverse=True)

    for alias, canonical in sorted_alias_pairs:
        text = re.sub(rf"\b{re.escape(alias)}\b", canonical, text)
    return text


def tokenize(text: str) -> set[str]:
    """
    Разбивает текст на токены (слова), удаляя знаки препинания и приводя их к нижнему регистру.

    Args:
        text: исходный текст

    Returns:
        множество токенов
    """
    text = normalize_words(text)
    tokens = re.findall(r"\w+(?:-\w+)*", text)
    return set(tokens) - STOP_WORDS


def find_relevant_knowledge(
    question: str,
    knowledge_base: list[dict],
) -> list[dict]:
    """
    Находит релевантные знания из базы знаний на основе вопроса.

    Args:
        question: вопрос пользователя
        knowledge_base: список словарей, представляющих базу знаний

    Returns:
        список релевантных знаний
    """
    question_tokens = tokenize(question)

    if not question_tokens:
        return []
    
    relevant_knowledge = []

    for knowledge in knowledge_base:
        knowledge_id = knowledge.get('id')
        topic = knowledge.get('topic')
        text = knowledge.get('text')

        record_tokens = text + " " + topic
        record_tokens = tokenize(record_tokens)

        relevance = (
            len(question_tokens & record_tokens)
            / (len(question_tokens)))

        if relevance > 0:
            relevant_knowledge.append(
                {
                    "id": knowledge_id,
                    "topic": topic,
                    "text": text,
                    "relevance": relevance
                }
            )

    sorted_relevant_knowledge = sorted(
        relevant_knowledge,
        key=lambda x: (-x["relevance"], x["id"])
    )
    return sorted_relevant_knowledge



def analyze_question(
    question: str,
    knowledge_base: list[dict],
) -> dict:
    """
    Анализирует вопрос пользователя, определяет его принадлежность
    к предметной области и выбирает релевантные записи базы знаний.

    Args:
        question: вопрос пользователя.
        knowledge_base: список словарей, представляющих базу знаний.

    Returns:
        словарь с результатами анализа вопроса, содержащий исходный
        вопрос, принадлежность к предметной области, выбранную тему,
        максимальную релевантность, ранжированные и выбранные записи
        базы знаний.
    """

    relevant_knowledge = find_relevant_knowledge(question, knowledge_base)
    selected_topic = None
    max_relevance = 0.0
    selected_knowledge = []
    question_tokenize = tokenize(question)

    if relevant_knowledge:
        max_relevance = relevant_knowledge[0]['relevance']
        
        if max_relevance >= MIN_RELEVANCE:
            selected_topic = relevant_knowledge[0].get('topic')

            for knowledge in knowledge_base:
                knowledge_topic = knowledge.get('topic')
                
                if knowledge_topic == selected_topic:
                    selected_knowledge.append(knowledge)

    in_scope = (
        max_relevance >= MIN_RELEVANCE
        or bool(question_tokenize & DOMAIN_KEYWORDS)
    )

    return {
        "question": question,
        "in_scope": in_scope,
        "selected_topic": selected_topic,
        "max_relevance": max_relevance,
        "ranked_knowledge": relevant_knowledge,
        "selected_knowledge": selected_knowledge
    }


def check_safety(
    question: str,
    answer: str,
    selected_knowledge: list[dict],
) -> list[dict]:
    """
    Проверяет ответ на наличие нарушений правил техники безопасности.

    Проверяются только правила, исходные формулировки которых
    присутствуют в выбранных записях базы знаний. Поиск нарушений
    выполняется по нормализованным шаблонам с учётом маркеров
    запрета перед шаблоном и после него. Проверяются все вхождения
    шаблона. Каждое нарушенное правило фиксируется не более одного раза.

    Правило разделения группы на подгруппы применяется только
    в случае, если указанное в вопросе количество участников
    превышает установленное пороговое значение.

    Args:
        question (str): Вопрос пользователя, используемый для
            определения количества участников занятия.
        answer (str): Проверяемый ответ системы.
        selected_knowledge (list[dict]): Релевантные записи базы знаний.

    Returns:
        list[dict]: Список обнаруженных нарушений. Каждый словарь
            содержит тип нарушения (safety_violation) и его описание
            (detail). Если нарушения не обнаружены, возвращается
            пустой список.

    Notes:
        Проверка основана на поиске подстрок и ограниченном наборе
        маркеров запрета, поэтому не учитывает все возможные
        смысловые и грамматические конструкции.
        Отсутствие упоминания правила в ответе не считается нарушением.
        Если количество участников неизвестно, условное правило
        разделения группы не проверяется.
    """
    group_size = extract_group_size(question)
    answer = normalize_words(answer)
    violations = []
    normalized_knowledge = [
        normalize_words(item['text'])
        for item in selected_knowledge
    ]

    for safety_rule in SAFETY_RULES:
        violation_found = False
        phrase = normalize_words(safety_rule.get('source_phrase'))

        if not any(phrase in text 
            for text in normalized_knowledge):
            continue

        if safety_rule.get('id') == 'group_splitting':
            match = re.search(r"больше\s+(\d+)\b", phrase)

            if not match:
                raise ValueError("Не удалось определить порог численности группы.")

            threshold = int(match.group(1))

            if group_size is None or group_size <= threshold:
                continue

        violation_patterns = safety_rule.get('violation_patterns')
        for pattern in violation_patterns:
            pattern = normalize_words(pattern)

            position = answer.find(pattern)
            while position != -1:
                prefix = answer[:position].strip()
                suffix = answer[position + len(pattern):].strip()

                is_negated = any(
                    prefix.endswith(word) or suffix.startswith(word)
                    for word in PROHIBITION_MARKERS
                )

                if not is_negated:
                    violation_found = True
                    pattern_detail = safety_rule.get('detail')
                    violations.append({
                        "type": "safety_violation",
                        "detail": pattern_detail
                    })
                    break

                position = answer.find(pattern, position + 1)

            if violation_found:
                break

    return violations
        

def extract_age(text: str) -> tuple[int, int] | None:
    """
    Извлекает возраст или возрастной диапазон из текста.

    Перед поиском текст нормализуется. Сначала выполняется поиск
    возрастного диапазона, затем — одиночного возраста с помощью
    регулярных выражений.

    Args:
        text (str): Исходный текст для анализа.

    Returns:
        tuple[int, int] | None: Кортеж с минимальным и максимальным
            возрастом. Если указан одиночный возраст, обе границы
            равны этому значению. Если возраст не найден,
            возвращается None.

    Examples:
        >>> extract_age("Для детей 9-11 лет")
        (9, 11)
        >>> extract_age("Ребёнку 10 лет")
        (10, 10)
        >>> extract_age("Занятие длится 60 минут")

    Notes:
        Функция распознаёт возраст, указанный со словом «лет».
        Формы «год» и «года» не поддерживаются. Порядок границ
        возрастного диапазона не проверяется.
    """
    text = normalize_text(text)
    match = re.search(r"(\d+)\s*-\s*(\d+)\s*(?:лет|год|года)\b", text)
    if match:
        min_age, max_age = int(match.group(1)), int(match.group(2))
        return (min_age, max_age)
        
    match = re.search(r"(\d+)\s*(?:лет|год|года)\b", text)
    if match:
        min_age = max_age = int(match.group(1))
        return (min_age, max_age)

    return None
    

def extract_duration(text: str) -> int | None:
    """
    Извлекает продолжительность занятия в минутах из текста.

    Перед поиском текст нормализуется. Продолжительность определяется
    с помощью регулярного выражения, поддерживающего различные
    формы написания единицы измерения: «минут», «мин», «минута»,
    «минуты».

    Args:
        text (str): Исходный текст для анализа.

    Returns:
        int | None: Продолжительность в минутах. Если совпадение
            не найдено, возвращается None.

    Examples:
        >>> extract_duration("Занятие длится 60 минут")
        60
        >>> extract_duration("Продолжительность 45 мин.")
        45
        >>> extract_duration("Для детей 9-11 лет") is None
        True

    Notes:
        Функция возвращает первое найденное совпадение.
        Продолжительность в часах, составные значения и диапазоны
        времени корректно не обрабатываются.
    """ 
    text = normalize_text(text)
    match = re.search(r"(\d+)\s*(?:минут|мин|минута|минуты)\b", text)
    if match:
        duration = int(match.group(1))
        return duration
    return None


def extract_tools(text: str) -> set[str]:
    """
    Извлекает известные инструменты и материалы из текста.

    Текст и названия инструментов нормализуются с помощью
    normalize_words(). Поиск выполняется по списку KNOWN_TOOLS
    с использованием регулярных выражений и учётом границ слов.

    Args:
        text (str): Исходный текст для анализа.

    Returns:
        set[str]: Множество канонических названий найденных
            инструментов и материалов. Если совпадения отсутствуют,
            возвращается пустое множество.

    Examples:
        >>> extract_tools("Нужны лобзик и наждачка")
        {'лобзик', 'наждачная бумага'}
        >>> extract_tools("Ножницы и ножницы")
        {'ножницы'}
        >>> extract_tools("Занятие длится 60 минут")
        set()

    Notes:
        Повторяющиеся инструменты учитываются только один раз.
        Распознавание синонимов и словоформ зависит от реализации
        normalize_words(). Инструменты, отсутствующие в KNOWN_TOOLS,
        не распознаются. Порядок элементов множества не гарантируется.
    """
    text = normalize_words(text)
    tools = set()

    for tool in KNOWN_TOOLS:
        normalized_tool = normalize_words(tool)
        match = re.search(rf"\b{re.escape(normalized_tool)}\b", text)
        if match:
            tools.add(tool)

    return tools


def extract_group_size(text: str) -> int | None:
    """
    Извлекает точное количество участников занятия из текста.

    Текст нормализуется с помощью normalize_words(). Количество
    участников определяется регулярным выражением по каноническим
    названиям «ребенок» и «участник». Для исключения условных
    значений проверяется наличие маркеров QUANTITY_MARKERS
    непосредственно перед найденным совпадением.

    Args:
        text (str): Исходный текст для анализа.

    Returns:
        int | None: Количество участников занятия. Если точное
            количество не найдено или указано условное значение,
            возвращается None.

    Examples:
        >>> extract_group_size("Занятие для 12 детей")
        12
        >>> extract_group_size("Группа из 25 человек")
        25
        >>> extract_group_size("Группа больше 10 человек") is None
        True
        >>> extract_group_size("Для детей 9-11 лет") is None
        True

    Notes:
        Функция анализирует только первое найденное совпадение.
        Проверка условного количества основана на ограниченном
        наборе маркеров QUANTITY_MARKERS и не охватывает все
        способы указания численности группы. Числовые диапазоны
        и приблизительные значения могут обрабатываться некорректно.
        Распознавание словоформ зависит от реализации normalize_words().
    """
    text = normalize_words(text)
    match = re.search(r"(\d+)\s*(?:ребенок|участник|человек)\b", text)
    if match:
        group_size = int(match.group(1))
        position = match.start()
        prefix = text[:position].strip()

        is_conditional = any(
            prefix.endswith(word)
            for word in QUANTITY_MARKERS
        )

        if not is_conditional:
            return group_size
    

    return None


def check_facts(
    answer: str,
    selected_knowledge: list[dict],
) -> list[dict]:
    """
    Проверяет соответствие фактов в ответе системы базе знаний.

    Из выбранных записей базы знаний и ответа извлекаются возраст,
    продолжительность занятия и инструменты. Фактическое нарушение
    фиксируется, если возраст выходит за допустимый диапазон,
    продолжительность отличается от утверждённой или ответ содержит
    инструменты, не предусмотренные программой занятия.

    При проверке инструментов учитываются только записи с описанием
    программ занятий, без правил техники безопасности и общих сведений.

    Args:
        answer (str): Проверяемый ответ системы.
        selected_knowledge (list[dict]): Релевантные записи базы знаний.

    Returns:
        list[dict]: Список обнаруженных фактических ошибок.
            Каждый словарь содержит тип нарушения (fact_error)
            и его описание (detail). Если ошибки не обнаружены,
            возвращается пустой список.

    Notes:
        Отсутствие факта в ответе или соответствующих сведений
        в базе знаний не считается фактической ошибкой.
        Распознавание фактов ограничено возможностями функций
        extract_age(), extract_duration() и extract_tools().
        Функция рассчитана на проверку фактов в рамках одной
        выбранной программы занятия.
    """
    violations = []
    knowledge_text = " ".join(
        item.get('text') for item in selected_knowledge
    )
    
    program_text = " ".join(
        item.get('text') for item in selected_knowledge
        if not item.get('text').startswith('ТБ:')
        and item.get('topic') != "общее"
    )

    actual_age = extract_age(answer)
    expected_age = extract_age(knowledge_text)
    actual_duration = extract_duration(answer)
    expected_duration = extract_duration(knowledge_text)
    actual_tools = extract_tools(answer)
    expected_tools = extract_tools(program_text)

    if actual_age is not None and expected_age is not None:
        actual_min, actual_max = actual_age
        expected_min, expected_max = expected_age

        if expected_min > actual_min or actual_max > expected_max:
            violations.append({
            "type": "fact_error",
            "detail": "Возраст не соответствует базе знаний."
        })

    if actual_duration is not None and expected_duration is not None:
        if actual_duration != expected_duration:
            violations.append({
            "type": "fact_error",
            "detail": "Продолжительность не соответствует базе знаний."
        })

    if actual_tools and expected_tools:
        unexpected_tools = actual_tools - expected_tools

        if unexpected_tools:
            violations.append({
                "type": "fact_error",
                "detail": (
                    "Инструменты не соответствуют базе знаний: "
                    f"{', '.join(sorted(unexpected_tools))}."
                )
            })

    return violations


def check_unsupported_claims(
    answer: str,
    selected_knowledge: list[dict],
) -> list[dict]:
    """
    Проверяет ответ на наличие неподтверждённых утверждений.

    Объединяет тексты релевантных записей базы знаний и вычисляет
    коэффициент лексического покрытия как отношение количества
    общих уникальных токенов к количеству уникальных токенов ответа.

    Если коэффициент покрытия ниже MIN_COVERAGE, фиксируется
    нарушение типа unsupported_claim.

    Args:
        answer (str): Проверяемый ответ системы.
        selected_knowledge (list[dict]): Релевантные записи базы знаний.

    Returns:
        list[dict]: Список обнаруженных нарушений. Каждый словарь
            содержит тип нарушения (unsupported_claim) и его описание
            (detail). Если нарушение не обнаружено или ответ
            не содержит токенов, возвращается пустой список.

    Notes:
        Лексическое покрытие является эвристической оценкой
        и не гарантирует смысловую достоверность утверждений.
        Результат проверки зависит от качества токенизации,
        полноты базы знаний и установленного порога MIN_COVERAGE.
    """
    violations = []

    knowledge_text = " ".join(
        item['text'] for item in selected_knowledge
    )

    answer_tokens = tokenize(answer)
    knowledge_tokens = tokenize(knowledge_text)

    if not answer_tokens:
        return violations

    common_tokens = answer_tokens & knowledge_tokens
    coverage = len(common_tokens) / len(answer_tokens)

    if coverage < MIN_COVERAGE:
        violations.append({
            "type": "unsupported_claim",
            "detail": (
                "Утверждения ответа недостаточно "
                "подтверждены базой знаний."
            )
        })

    return violations


def calculate_confidence(
    question_context: dict,
    violations: list[dict],
) -> float:
    """
    Рассчитывает эвристическую уверенность в вердикте верификатора.

    Базовая уверенность определяется по результатам проверки
    ответа и наличию релевантных записей базы знаний.
    При неоднозначности выбора между различными темами
    уверенность уменьшается на установленную величину.

    Args:
        question_context (dict): Результат анализа вопроса,
            содержащий сведения о предметной области, выбранной
            теме, релевантности и записях базы знаний.
        violations (list[dict]): Список обнаруженных нарушений.

    Returns:
        float: Уровень уверенности в диапазоне от 0 до 1,
            округлённый согласно параметру rounding_precision
            из CONFIDENCE_CONFIG.

    Notes:
        Все настраиваемые параметры расчёта определяются
        в CONFIDENCE_CONFIG.
        Для промежуточного округления разницы релевантности
        используется параметр relevance_rounding_precision.
        Общая тема не участвует в оценке неоднозначности поиска.
        При выборе темы «общее» штраф за неоднозначность
        не применяется.
        Уверенность является экспертной эвристической оценкой,
        а не статистически откалиброванной вероятностью.
    """
    in_scope = question_context['in_scope']
    selected_topic = question_context['selected_topic']
    selected_knowledge = question_context['selected_knowledge']
    ranked_knowledge = question_context['ranked_knowledge']

    violation_types = {
        item['type'] for item in violations
    }


    if not in_scope:
        confidence = CONFIDENCE_CONFIG['out_of_scope']

    elif not selected_knowledge:
        confidence = CONFIDENCE_CONFIG['no_knowledge']

    elif 'safety_violation' in violation_types:
        confidence = CONFIDENCE_CONFIG['safety_violation']

    elif 'fact_error' in violation_types:
        confidence = CONFIDENCE_CONFIG['fact_error']

    elif 'unsupported_claim' in violation_types:
        confidence = CONFIDENCE_CONFIG['unsupported_claim']

    else:
        confidence = CONFIDENCE_CONFIG['consistent']

    if in_scope and selected_knowledge and selected_topic != 'общее':
        topic_scores = {}

        for item in ranked_knowledge:
            topic = item['topic']
            relevance = item['relevance']

            if topic == 'общее':
                continue

            topic_scores[topic] = max(
                topic_scores.get(topic, 0.0),
                relevance
            )

        scores = sorted(topic_scores.values(), reverse=True)

        if len(scores) >= 2:
            difference = round(
                scores[0] - scores[1],
                CONFIDENCE_CONFIG["relevance_rounding_precision"]
            )

            if difference < CONFIDENCE_CONFIG['ambiguity_threshold']:
                confidence -= CONFIDENCE_CONFIG['ambiguity_penalty']

    return round(
        max(0.0, min(1.0, confidence)),
        CONFIDENCE_CONFIG["rounding_precision"]
    )


def verify_answer(
    question: str,
    answer: str,
    knowledge_base: list[dict],
) -> dict:
    """
    Выполняет комплексную проверку ответа системы по базе знаний.

    Определяет принадлежность вопроса предметной области,
    проверяет соблюдение правил техники безопасности,
    соответствие фактов и подтверждённость утверждений.
    Формирует итоговый вердикт и рассчитывает уверенность
    в результате проверки.

    Args:
        question (str): Исходный вопрос пользователя.
        answer (str): Проверяемый ответ системы.
        knowledge_base (list[dict]): Полная база знаний.

    Returns:
        dict: Результат проверки, содержащий:
            verdict — итоговый вердикт;
            violations — список обнаруженных нарушений;
            confidence — уровень уверенности.

    Notes:
        Нарушения безопасности имеют приоритет при формировании
        списка нарушений. Общие правила добавляются только
        для проверки безопасности.

        Проверка неподтверждённых утверждений выполняется
        при отсутствии нарушений безопасности и фактических ошибок.

        Уверенность является эвристической оценкой,
        а не статистически откалиброванной вероятностью.
    """
    question_context = analyze_question(question, knowledge_base)
    violations = []


    if not question_context['in_scope']:
        confidence = calculate_confidence(
            question_context, violations
        )

        return {
            "verdict": "out_of_scope",
            "violations": violations,
            "confidence": confidence,
        }

    selected_knowledge = question_context['selected_knowledge']

    selected_ids = {
        item['id'] for item in selected_knowledge
    }

    general_knowledge = [
        item for item in knowledge_base
        if item['topic'] == 'общее'
        and item['id'] not in selected_ids
    ]

    safety_knowledge = selected_knowledge + general_knowledge

    violations.extend(
        check_safety(question, answer, safety_knowledge)
    )

    violations.extend(
        check_facts(answer, selected_knowledge)
    )

    if not violations:
        if not tokenize(answer):
            violations.append({
                "type": "unsupported_claim",
                "detail": "Ответ не содержит содержательных утверждений."
            })
        else:
            violations.extend(
                check_unsupported_claims(answer, selected_knowledge)
            )

    verdict = "inconsistent" if violations else "consistent"

    confidence = calculate_confidence(
        question_context, violations
    )

    return {
        "verdict": verdict,
        "violations": violations,
        "confidence": confidence,
    }