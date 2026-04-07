import os
import asyncio
from dotenv import load_dotenv
from aiogram import Bot, Dispatcher, types, F
from aiogram.filters import CommandStart, Command
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("TG-Bot")

from agent import RagAgent

# Загружаем переменные окружения
load_dotenv()

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not BOT_TOKEN or BOT_TOKEN == "123456789:ABCDefghIJKLmnopQRSTuvwxYZ":
    print("Ошибка: Пожалуйста, установите правильный TELEGRAM_BOT_TOKEN в файле .env")
    exit(1)

# Инициализируем бота и диспетчер
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

# Инициализируем нашего RAG-агента
print("Запуск RAG-агента...")
rag_agent = RagAgent()

@dp.message(CommandStart())
async def cmd_start(message: types.Message):
    await message.answer(
        "Привет! Я умный ассистент с RAG-памятью.\n\n"
        "Отправь мне ссылку чтобы я ее прочитал, попроси запомнить факт о тебе, "
        "или задай любой вопрос, и я поищу ответы в нашей локальной базе знаний!"
    )

@dp.message(Command("help"))
async def cmd_help(message: types.Message):
    await message.answer(
        "Мои возможности:\n"
        "- Отправь ссылку, и я сохраню её в память.\n"
        "- Скажи 'запомни: ...' чтобы я запомнил факт о тебе.\n"
        "- Задавай вопросы по базе знаний."
    )

@dp.message(F.text)
async def process_message(message: types.Message):
    # Показываем статус "печатает", чтобы пользователь видел, что бот работает
    await bot.send_chat_action(chat_id=message.chat.id, action="typing")
    
    # Регистрация контекста (ID пользователя и ID чата для длительной памяти и короткой сессии)
    user_id = str(message.from_user.id)
    thread_id = str(message.chat.id)
    
    logger.info(f"Получено сообщение от {user_id}: '{message.text}'")
    
    try:
        # Поскольку вызов агента является синхронным, а бот асинхронный,
        # мы запускаем вызов логики LangGraph в отдельном потоке
        response = await asyncio.to_thread(
            rag_agent.invoke,
            message=message.text,
            thread_id=thread_id,
            user_id=user_id
        )
        await message.answer(response)
    except Exception as e:
        await message.answer(f"Произошла ошибка при обработке запроса: {str(e)}")

async def main():
    print("Бот успешно запущен и готов к работе!")
    # Запускаем поллинг сервера Телеграм (ожидание новых сообщений)
    await dp.start_polling(bot)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Бот остановлен вручную.")
