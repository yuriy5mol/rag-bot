import os
import time
import requests
import urllib3
import logging
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
from dataclasses import dataclass

# Настройка логирования
logger = logging.getLogger("RAG-Agent")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
from dataclasses import dataclass
from bs4 import BeautifulSoup

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools import tool
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import SystemMessage, HumanMessage, AnyMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from typing_extensions import TypedDict, Annotated
import operator
from dotenv import load_dotenv

# Загрузка переменных окружения
load_dotenv()

# ==============================================================================
# Определения состояния (State Definitions)
# ==============================================================================

class AgentState(TypedDict):
    """Состояние, которое хранится и обновляется агентом LangGraph."""
    messages: Annotated[list[AnyMessage], operator.add]

# ==============================================================================
# Инструменты (Tools)
# ==============================================================================

def get_vector_store(namespace: str) -> PineconeVectorStore:
    """Вспомогательная функция для корректной инициализации PineconeVectorStore."""
    index_name = os.getenv("PINECONE_INDEX", "default-index")
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small", 
        dimensions=1536
    )
    # Интеграция LangChain берет на себя всю работу с Pinecone "под капотом".
    # Текст из чанков автоматически сохраняется в метаданных вектора под ключом 'text'.
    return PineconeVectorStore(
        index_name=index_name,
        embedding=embeddings,
        namespace=namespace
    )

@tool
def read_and_store_url(url: str, config: RunnableConfig) -> str:
    """
    Полезно для чтения содержимого страницы по URL, парсинга, создания векторных чанков 
    и их сохранения в векторной базе данных для будущего поиска.
    """
    try:
        logger.info(f"Начало чтения URL: {url}")
        # Отключаем проверку SSL (verify=False), чтобы избежать ошибок сертификата на некоторых машинах
        response = requests.get(url, timeout=10, verify=False)
        response.raise_for_status()
        
        # Используем response.content вместо response.text, чтобы BeautifulSoup сам
        # правильно определил кодировку (например, windows-1251 на proza.ru)
        soup = BeautifulSoup(response.content, "html.parser")
        # Очищаем текст от скриптов и стилей
        for script_or_style in soup(["script", "style"]):
            script_or_style.extract()
        # Вытаскиваем текст, удаляя лишние переводы строк
        text = soup.get_text(separator="\n", strip=True)
        
        # Разбиваем текст на чанки
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        texts = splitter.split_text(text)
        
        # Получаем user_id из конфигурации
        user_id = config.get("configurable", {}).get("user_id", "default")
        namespace = f"user_{user_id}"
        
        # Подключаемся к векторной базе данных
        vector_store = get_vector_store(namespace)
        
        # Добавляем документы и их чанки как векторы (создаем НЕЗАВИСИМЫЕ словари, 
        # иначе LangChain перезапишет текст всех чанков последним из-за ссылок Python)
        metadatas = [{"source": url} for _ in range(len(texts))]
        vector_store.add_texts(texts=texts, metadatas=metadatas)
        
        # Обязательно: даем Pinecone несколько секунд на индексацию
        logger.info(f"Сохранено {len(texts)} чанков с URL. Ожидание индексации Pinecone...")
        time.sleep(3)
        
        return f"Успешно прочитан URL {url} и сохранено {len(texts)} векторизованных чанков в базу знаний."
    except Exception as e:
        logger.error(f"Ошибка при чтении URL {url}: {e}")
        return f"Не удалось прочитать и сохранить URL из-за ошибки: {str(e)}"

@tool
def search_knowledge_base(query: str, config: RunnableConfig) -> str:
    """
    Полезно для выполнения запросов к векторной базе данных пользователя, чтобы отвечать 
    на вопросы о ранее сохраненных страницах (URL) или знаниях.
    """
    try:
        logger.info(f"Поиск в Pinecone по запросу: '{query}'")
        user_id = config.get("configurable", {}).get("user_id", "default")
        namespace = f"user_{user_id}"
        
        vector_store = get_vector_store(namespace)
        # Получаем наиболее релевантные документы на основе семантического сходства
        docs = vector_store.similarity_search(query, k=5)
        
        if not docs:
            logger.info("Ничего не найдено в базе знаний.")
            return "В базе знаний не найдено релевантной информации."
            
        logger.info(f"Найдено {len(docs)} релевантных документов.")
        formatted = "\n\n".join([f"Источник: {doc.metadata.get('source', 'неизвестно')}\n{doc.page_content}" for doc in docs])
        return f"Найдена релевантная информация:\n{formatted}"
    except Exception as e:
        logger.error(f"Ошибка поиска: {e}")
        return f"Не удалось выполнить поиск в базе знаний из-за ошибки: {str(e)}"

@tool
def remember_user_fact(fact: str, config: RunnableConfig) -> str:
    """
    Полезно для сохранения важных фактов, деталей и предпочтений о пользователе в долговременную память.
    """
    try:
        user_id = config.get("configurable", {}).get("user_id", "default")
        namespace = f"user_{user_id}"
        vector_store = get_vector_store(namespace)
        
        # Добавляем факт как документ
        vector_store.add_texts(texts=[fact], metadatas=[{"type": "user_fact"}])
        logger.info("Факт передан в Pinecone. Ожидание индексации...")
        time.sleep(2)  # Небольшая пауза для индексации
        
        return "Факт успешно сохранен в памяти."
    except Exception as e:
        logger.error(f"Ошибка сохранения факта: {e}")
        return f"Не удалось сохранить факт из-за ошибки: {str(e)}"

@tool
def get_current_weather(city: str) -> str:
    """
    Полезно для получения текущей погоды в заданном городе.
    Входные данные: название города (например, 'Москва', 'Лондон').
    """
    try:
        logger.info(f"Запрос погоды для города: {city}")
        # Получаем координаты города (API не требует ключа)
        geocode_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1&language=ru&format=json"
        geo_data = requests.get(geocode_url, timeout=5).json()
        
        if not geo_data.get("results"):
            return f"Город '{city}' не найден."
            
        lat = geo_data["results"][0]["latitude"]
        lon = geo_data["results"][0]["longitude"]
        city_name = geo_data["results"][0]["name"]
        
        # Получаем погоду по координатам
        weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
        weather_data = requests.get(weather_url, timeout=5).json()
        
        temp = weather_data["current_weather"]["temperature"]
        windspeed = weather_data["current_weather"]["windspeed"]
        
        return f"Текущая погода в г. {city_name}: {temp}°C, скорость ветра {windspeed} км/ч."
    except Exception as e:
        logger.error(f"Ошибка получения погоды: {e}")
        return f"Не удалось получить погоду для {city}: {str(e)}"

TOOLS = [read_and_store_url, search_knowledge_base, remember_user_fact, get_current_weather]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

# ==============================================================================
# Ядро агента LangGraph (LangGraph Agent Core)
# ==============================================================================

class RagAgent:
    def __init__(self):
        # 1. Инициализация LLM модели
        self.model = ChatOpenAI(
            model="gpt-5.4-mini-2026-03-17",
            temperature=0
        )
        
        # Привязка инструментов к модели
        self.model_with_tools = self.model.bind_tools(TOOLS)
        
        # 2. Добавление логики контрольных точек (чекпойнтов) LangGraph
        self.checkpointer = InMemorySaver()
        
        # 3. Сборка графа рабочих процессов (Workflow)
        self.app = self._build_graph()

    def _build_graph(self):
        from langchain.messages import ToolMessage
        
        workflow = StateGraph(AgentState)
        
        def call_model(state: AgentState):
            system_prompt = SystemMessage(
                content="Ты - умный, контекстозависимый RAG-ассистент в Telegram. "
                        "Твоя задача - помогать пользователю и запоминать важную информацию.\n\n"
                        "У тебя есть инструменты:\n"
                        "- read_and_store_url: если пользователь прислал ссылку и просит прочитать или запомнить страницу.\n"
                        "- remember_user_fact: если пользователь просит запомнить факт о себе.\n"
                        "- search_knowledge_base: используй перед ответом на вопрос, если нужно вспомнить сохраненные факты.\n"
                        "- get_current_weather: используй для узнавания текущей погоды в любом городе.\n\n"
                        "Отвечай кратко, по делу и дружелюбно."
            )
            messages = [system_prompt] + state["messages"]
            logger.info("Агент: запрашиваю LLM...")
            response = self.model_with_tools.invoke(messages)
            if response.tool_calls:
                logger.info(f"Агент решил использовать инструменты: {[t['name'] for t in response.tool_calls]}")
            else:
                logger.info("Агент сформировал финальный ответ (без инструментов).")
            return {"messages": [response]}
            
        def call_tools(state: AgentState, config: RunnableConfig):
            """Исполняет запрошенные вызовы инструментов."""
            last_message = state["messages"][-1]
            tool_outputs = []
            
            for tool_call in last_message.tool_calls:
                logger.info(f"  -> Исполнение: {tool_call['name']}({tool_call.get('args', {})})")
                tool = TOOLS_BY_NAME[tool_call["name"]]
                observation = tool.invoke(tool_call, config=config)
                logger.info(f"  <- Результат от {tool_call['name']}: {str(observation)[:100]}...")
                tool_outputs.append(ToolMessage(
                    content=str(observation), 
                    tool_call_id=tool_call["id"]
                ))
            return {"messages": tool_outputs}

        def router(state: AgentState):
            last_message = state["messages"][-1]
            if last_message.tool_calls:
                return "tools"
            return END
            
        workflow.add_node("agent", call_model)
        workflow.add_node("tools", call_tools)
        
        workflow.add_edge(START, "agent")
        workflow.add_conditional_edges("agent", router, ["tools", END])
        workflow.add_edge("tools", "agent")
        
        return workflow.compile(checkpointer=self.checkpointer)

    def invoke(self, message: str, thread_id: str, user_id: str):
        """Вызов агента с передачей текста разговора."""
        config = {
            "configurable": {"thread_id": thread_id, "user_id": user_id}
        }
        
        # Запуск графа
        response_state = self.app.invoke(
            {"messages": [HumanMessage(content=message)]},
            config=config
        )
        
        return response_state["messages"][-1].content


# ==============================================================================
# Исполняемые тесты (Тестовая проверка)
# ==============================================================================
if __name__ == "__main__":
    print("Инициализация тестового окружения...")
    
    # Проверка обязательных переменных
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY не установлен. Пропуск выполнения.")
        exit(0)
    if not os.getenv("PINECONE_API_KEY"):
        print("PINECONE_API_KEY не установлен. Пропуск выполнения.")
        exit(0)
        
    print("🚀 Запуск RAG-агента...")
    bot = RagAgent()
    
    thread = "test-session-123"
    uid = "test_user_01"
    
    # Тест 1: Загрузка сайта в память
    print("\n[Пользователь]: Запомни эту страницу: https://example.com")
    resp_1 = bot.invoke("Запомни эту страницу: https://example.com", thread_id=thread, user_id=uid)
    print(f"[Агент]: {resp_1}")
    
    # Тест 2: Извлечение из базы Pinecone
    print("\n[Пользователь]: Что написано на странице, которую я тебе отправил?")
    resp_2 = bot.invoke("Что написано на странице, которую я тебе отправил?", thread_id=thread, user_id=uid)
    print(f"[Агент]: {resp_2}")
