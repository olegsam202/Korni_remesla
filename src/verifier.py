import re

from src.config import (
    WORD_ALIASES,
    STOP_WORDS,
    DOMAIN_KEYWORDS,
    MIN_RELEVANCE,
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


