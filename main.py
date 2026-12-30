from __future__ import annotations

import asyncio
import logging
import random
import re
import sys

from vkbottle import PhotoMessageUploader
from vkbottle.bot import Bot, Message

from config import load_settings
from core.database import ChatDatabase
from core.chat_commands import parse_chat_command
from core.image_search import (
    SEARCH_PAGE_SIZE,
    ImageSearchError,
    OpenverseImageSearch,
    parse_image_search_request,
)
from core.ollama_client import OllamaClient, OllamaError
from core.reactions import is_directly_addressed
from core.vk_events import incoming_event_key
from core.vk_images import download_message_photos, extract_photo_urls


def configure_logging(level: str) -> None:
    numeric_level = getattr(logging, level, logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    # VKBottle may configure logging before this function is called.
    # Set levels explicitly so its DEBUG traffic does not flood the console.
    logging.getLogger().setLevel(numeric_level)
    logging.getLogger("vkbottle").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def split_vk_message(text: str, limit: int) -> list[str]:
    """Split long model output without dropping text."""
    text = (text or "").strip()
    if not text:
        return []
    chunks: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit + 1)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit + 1)
        if cut < limit // 2:
            cut = limit
        chunks.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        chunks.append(text)
    return chunks


def visible_vk_text(text: str) -> str:
    return re.sub(r"\[(?:id|club|public)\d+\|([^\]]+)\]", r"\1", text or "")


def build_bot():
    settings = load_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("spoilernaya")

    from core.vkbottle_compat import rebuild_message_send_response_models

    rebuild_message_send_response_models()
    bot = Bot(token=settings.vk_token)
    photo_uploader = PhotoMessageUploader(bot.api)
    image_search = OpenverseImageSearch()
    # Keeps follow-up «ещё» searches separate for each conversation.
    last_image_search: dict[int, dict[str, int | str]] = {}
    database = ChatDatabase(settings.database_path)
    logger.info("SQLite database: %s", database.path)
    ollama = OllamaClient(
        host=settings.ollama_host,
        model=settings.ollama_model,
        timeout=settings.ollama_timeout,
        temperature=settings.ollama_temperature,
        num_predict=settings.ollama_num_predict,
    )

    username_cache: dict[int, str] = {}
    memory_refresh_tasks: dict[int, asyncio.Task[None]] = {}
    last_activity: dict[int, float] = {}
    series_tasks: dict[int, asyncio.Task[None]] = {}
    proactive_tasks: dict[int, asyncio.Task[None]] = {}
    proactive_daily_counts: dict[int, tuple[str, int]] = {}
    proactive_delay_min = 15 * 60
    proactive_delay_max = 30 * 60
    proactive_daily_limit = 3
    series_interval = 3.0

    async def send_peer_text(peer_id: int, text: str) -> None:
        for chunk in split_vk_message(text, settings.max_message_length):
            await bot.api.messages.send(
                peer_id=peer_id, message=chunk,
                random_id=random.randint(1, 2**31 - 1),
            )

    async def run_series(peer_id: int, count: int, mode: str, fixed_text: str = "") -> None:
        instructions = {
            "flood": "Продолжай текущую тему беседы живо и естественно. Добавь новую мысль или уместную реакцию, не повторяй сказанное.",
            "chat": "Веди себя как обычный участник дружеской групповой беседы. Напиши короткую естественную реплику, которая органично продолжает текущую тему.",
            "monologue": "Продолжай связный монолог по текущей теме. Это очередная часть одного выступления: не начинай заново и не повторяй предыдущие части.",
            "questions": "Задай участникам один конкретный, интересный и не банальный вопрос по контексту беседы. Не повторяй предыдущие вопросы.",
            "jokes": "Придумай одну новую короткую шутку, подходящую к контексту беседы. Не повторяй предыдущие шутки.",
        }
        try:
            for index in range(count):
                if mode == "spam":
                    answer = fixed_text
                else:
                    answer = await ollama.generate(
                        database.get_history(peer_id, settings.context_messages),
                        database.get_memory_context(peer_id),
                        extra_instruction=(
                            instructions[mode] + f" Это сообщение {index + 1} из {count}. "
                            "Верни только текст одной реплики, без нумерации и пояснений."
                        ),
                    )
                database.add_assistant_message(peer_id, answer)
                await send_peer_text(peer_id, answer)
                if index + 1 < count:
                    await asyncio.sleep(series_interval)
        except asyncio.CancelledError:
            logger.info("Message series stopped: peer=%s mode=%s", peer_id, mode)
            raise
        except OllamaError as exc:
            logger.warning("Message series generation failed for peer %s: %s", peer_id, exc)
            await send_peer_text(peer_id, f"Не удалось продолжить серию: {exc}")
        except Exception:
            logger.exception("Unexpected message series error in peer %s", peer_id)
            await send_peer_text(peer_id, "Серия остановлена из-за внутренней ошибки.")

    async def proactive_after_idle(peer_id: int, activity_mark: float) -> None:
        try:
            await asyncio.sleep(random.uniform(proactive_delay_min, proactive_delay_max))
            if last_activity.get(peer_id) != activity_mark or not database.is_proactive_enabled(peer_id):
                return
            active = series_tasks.get(peer_id)
            if active is not None and not active.done():
                return

            from datetime import date
            day_key = date.today().isoformat()
            previous_day, sent_count = proactive_daily_counts.get(peer_id, (day_key, 0))
            if previous_day != day_key:
                sent_count = 0
            if sent_count >= proactive_daily_limit:
                return

            history = database.get_history(peer_id, settings.context_messages)
            if not history:
                return
            answer = await ollama.generate(
                history, database.get_memory_context(peer_id),
                extra_instruction=(
                    "Ты находишься в групповой беседе и сейчас никто не обращается к тебе. "
                    "Самостоятельно начни естественный разговор: подхвати одну из недавних тем, "
                    "заметь интересную деталь или задай участникам уместный открытый вопрос. "
                    "Не говори, что тебе скучно, не упоминай таймер или настройки. "
                    "Не выдумывай события. Сделай одну короткую реплику, не более двух предложений. "
                    "Если подходящей темы нет, верни ровно [SKIP]."
                ),
            )
            if answer.strip() == "[SKIP]" or last_activity.get(peer_id) != activity_mark:
                return
            database.add_assistant_message(peer_id, answer)
            await send_peer_text(peer_id, answer)
            proactive_daily_counts[peer_id] = (day_key, sent_count + 1)
            logger.info("Proactive message sent: peer=%s daily_count=%s", peer_id, sent_count + 1)
        except asyncio.CancelledError:
            raise
        except OllamaError as exc:
            logger.warning("Proactive generation failed for peer %s: %s", peer_id, exc)
        except Exception:
            logger.exception("Unexpected proactive message error in peer %s", peer_id)

    def schedule_proactive(peer_id: int) -> None:
        if not database.is_proactive_enabled(peer_id):
            return
        current = proactive_tasks.get(peer_id)
        if current is not None and not current.done():
            current.cancel()
        activity_mark = last_activity.get(peer_id)
        if activity_mark is None:
            return
        task = asyncio.create_task(proactive_after_idle(peer_id, activity_mark))
        proactive_tasks[peer_id] = task

        def cleanup(done_task: asyncio.Task[None]) -> None:
            if proactive_tasks.get(peer_id) is done_task:
                proactive_tasks.pop(peer_id, None)

        task.add_done_callback(cleanup)

    async def refresh_memory_after_idle(peer_id: int) -> None:
        """Update long-term memory only after the current conversation becomes idle."""
        loop = asyncio.get_running_loop()
        try:
            # Give the conversation time to continue. A new message cancels this task.
            while True:
                remaining = 10.0 - (loop.time() - last_activity.get(peer_id, loop.time()))
                if remaining <= 0:
                    break
                await asyncio.sleep(min(remaining, 2.0))

            memory_state = database.get_memory_state(peer_id)
            memory_batch, memory_cutoff = database.get_memory_batch(
                peer_id,
                after_id=int(memory_state["through_message_id"]),
                keep_recent=settings.context_messages,
            )
            if len(memory_batch) < 8:
                return

            updated_memory = await ollama.update_memory(
                previous_summary=str(memory_state["summary"]),
                messages=memory_batch,
                existing_user_memories=database.get_user_memories(peer_id),
            )
            database.save_memory(
                peer_id=peer_id,
                summary=updated_memory["chat_summary"],
                through_message_id=memory_cutoff,
                user_memories=updated_memory["user_memories"],
            )
            logger.info(
                "Long-term memory updated in background: peer=%s "
                "summarized_messages=%s participants=%s",
                peer_id,
                len(memory_batch),
                len(updated_memory["user_memories"]),
            )
        except asyncio.CancelledError:
            raise
        except OllamaError as exc:
            logger.warning("Background memory update failed for peer %s: %s", peer_id, exc)
        except Exception:
            logger.exception("Unexpected background memory error in peer %s", peer_id)

    def schedule_memory_refresh(peer_id: int) -> None:
        current = memory_refresh_tasks.get(peer_id)
        if current is not None and not current.done():
            return
        task = asyncio.create_task(refresh_memory_after_idle(peer_id))
        memory_refresh_tasks[peer_id] = task

        def cleanup(done_task: asyncio.Task[None]) -> None:
            if memory_refresh_tasks.get(peer_id) is done_task:
                memory_refresh_tasks.pop(peer_id, None)

        task.add_done_callback(cleanup)

    async def get_username(user_id: int) -> str:
        if user_id in username_cache:
            return username_cache[user_id]
        try:
            users = await bot.api.users.get(user_ids=[user_id])
            if users:
                user = users[0]
                name = f"{user.first_name} {user.last_name}".strip()
                if name:
                    username_cache[user_id] = name
                    return name
        except Exception as exc:
            logger.debug("Could not resolve VK user %s: %s", user_id, exc)
        username_cache[user_id] = f"id{user_id}"
        return username_cache[user_id]

    @bot.on.message()
    async def handle_message(message: Message):
        raw_peer_id = getattr(message, "peer_id", None)
        raw_user_id = getattr(message, "from_id", None)
        if raw_peer_id is None or raw_user_id is None:
            return
        peer_id = int(raw_peer_id)
        user_id = int(raw_user_id)
        message_id = int(message.id) if getattr(message, "id", None) else None
        event_key = incoming_event_key(message)
        text = visible_vk_text(str(message.text or "").strip())

        # Ignore service events and messages from communities, but accept photo-only messages.
        if user_id <= 0:
            return
        if settings.allowed_peer_ids and peer_id not in settings.allowed_peer_ids:
            return

        photo_message = message
        if getattr(message, "is_cropped", False):
            try:
                # VK may send a shortened event without full attachment metadata.
                # VKBottle 4.3+ can fetch the complete message by conversation_message_id.
                photo_message = await message.get_full_message()
            except Exception as exc:
                logger.warning("Could not fetch full VK message attachments: %s", exc)

        photo_urls = extract_photo_urls(photo_message)
        if not text and not photo_urls:
            return
        photos = await download_message_photos(photo_message, logger)

        # Keep the photo marker in text history and the actual image bytes in SQLite.
        # This lets later messages refer to a picture even when the photo was sent
        # several turns earlier.
        stored_content = text
        if photo_urls:
            if not stored_content:
                stored_content = "Пользователь отправил фотографию."
            stored_content += (
                f"\n[Прикреплено фотографий: {len(photos)} из {len(photo_urls)} загружено.]"
            )
            if not photos:
                stored_content += " Фото не удалось загрузить для визуального анализа."

        # A user message is stored even when it is not addressed to the bot.
        # This lets the model see the full conversation, including other members.
        username = await get_username(user_id)

        is_private = peer_id == user_id
        is_new = database.add_user_message(
            peer_id=peer_id,
            user_id=user_id,
            username=username,
            content=stored_content,
            vk_message_id=message_id,
            event_key=event_key,
            images=photos,
        )
        if not is_new:
            logger.info(
                "Duplicate VK event ignored: peer=%s message_id=%s event_key=%s",
                peer_id, message_id, event_key,
            )
            return

        last_activity[peer_id] = asyncio.get_running_loop().time()
        pending_proactive_task = proactive_tasks.get(peer_id)
        if pending_proactive_task is not None and not pending_proactive_task.done():
            pending_proactive_task.cancel()
        if peer_id != user_id:
            schedule_proactive(peer_id)
        pending_memory_task = memory_refresh_tasks.get(peer_id)
        if pending_memory_task is not None and not pending_memory_task.done():
            pending_memory_task.cancel()

        if text.lower().strip() in {"/clear", "/очистить", "!clear", "!очистить"}:
            database.clear_peer(peer_id)
            await message.answer("Контекст этой беседы очищен.")
            return

        command = parse_chat_command(text)
        if command is not None:
            if user_id not in settings.admin_ids:
                await message.answer(
                    "Команды управления доступны только администраторам. "
                    "Добавь свой VK ID в VK_ADMIN_IDS в файле .env."
                )
                return
            if command.name == "help":
                await message.answer(
                    "Команды SpoilernayaAI:\n"
                    "!спам текст [1-10] — повторить заданный текст;\n"
                    "!флуд [1-10] — разные реплики по теме;\n"
                    "!болталка [1-10] — поддерживать разговор;\n"
                    "!монолог [1-10] — связный монолог частями;\n"
                    "!вопросы [1-10] — задать разные вопросы;\n"
                    "!шутки [1-10] — отправить разные шутки;\n"
                    "!стоп — остановить серию;\n"
                    "!инициатива вкл/выкл — самостоятельные реплики;\n"
                    "!статус — состояние функций."
                )
                return
            if command.name in {"usage_spam", "usage_count", "invalid_count", "initiative_help"}:
                messages = {
                    "usage_spam": "Формат: !спам текст [количество от 1 до 10]",
                    "usage_count": "Укажи количество: например, !шутки 5. Допустимо от 1 до 10.",
                    "invalid_count": "Количество сообщений должно быть от 1 до 10.",
                    "initiative_help": "Формат: !инициатива вкл или !инициатива выкл",
                }
                await message.answer(messages[command.name])
                return
            if command.name == "initiative":
                database.set_proactive_enabled(peer_id, bool(command.enabled))
                if command.enabled:
                    schedule_proactive(peer_id)
                    await message.answer(
                        "Самостоятельные реплики включены: после 15–30 минут тишины, "
                        "не более 3 раз в сутки."
                    )
                else:
                    pending = proactive_tasks.pop(peer_id, None)
                    if pending is not None:
                        pending.cancel()
                    await message.answer("Самостоятельные реплики отключены.")
                return
            if command.name == "status":
                enabled = database.is_proactive_enabled(peer_id)
                active = series_tasks.get(peer_id)
                running = active is not None and not active.done()
                await message.answer(
                    "Состояние SpoilernayaAI:\n"
                    f"Самостоятельные реплики: {'включены' if enabled else 'выключены'}\n"
                    f"Серия сообщений: {'выполняется' if running else 'не запущена'}\n"
                    "Максимум в серии: 10 сообщений\n"
                    f"Интервал: {int(series_interval)} сек."
                )
                return
            if command.name == "stop":
                active = series_tasks.pop(peer_id, None)
                if active is not None and not active.done():
                    active.cancel()
                    await message.answer("Останавливаю серию сообщений.")
                else:
                    await message.answer("Сейчас активной серии нет.")
                return
            if command.name in {"spam", "flood", "chat", "monologue", "questions", "jokes"}:
                active = series_tasks.get(peer_id)
                if active is not None and not active.done():
                    await message.answer("В этой беседе уже выполняется серия. Сначала используй !стоп.")
                    return
                task = asyncio.create_task(
                    run_series(peer_id, command.count, command.name, command.text)
                )
                series_tasks[peer_id] = task

                def cleanup_series(done_task: asyncio.Task[None]) -> None:
                    if series_tasks.get(peer_id) is done_task:
                        series_tasks.pop(peer_id, None)

                task.add_done_callback(cleanup_series)
                await message.answer(
                    f"Запускаю серию из {command.count} сообщений."
                )
                return

        # Search is an explicit tool action; the language model never fabricates image URLs.
        image_request = parse_image_search_request(
            text,
            last_image_search.get(peer_id),
        )
        if image_request is not None:
            try:
                results = await image_search.search(
                    image_request.query,
                    limit=3,
                    offset=image_request.offset,
                )
                if not results:
                    await message.answer(
                        f"По запросу «{image_request.query}» подходящих изображений не нашёл."
                    )
                    return

                attachments: list[str] = []
                sent_attributions: list[str] = []
                for result in results:
                    try:
                        image_bytes = await image_search.download(result)
                        attachment = await photo_uploader.upload(
                            file_source=image_bytes,
                            peer_id=peer_id,
                        )
                        attachments.append(str(attachment))
                        sent_attributions.append(result.attribution)
                    except Exception:
                        logger.exception(
                            "Could not upload image result %r to VK", result.title
                        )

                last_image_search[peer_id] = {
                    "query": image_request.query,
                    "offset": image_request.offset + SEARCH_PAGE_SIZE,
                }
                if attachments:
                    caption = (
                        f"Нашёл изображения по запросу «{image_request.query}»."
                        + "\n\n"
                        + "\n".join(sent_attributions)
                    )
                    await message.answer(caption, attachment=",".join(attachments))
                    logger.info(
                        "Image search sent: peer=%s query=%r count=%s",
                        peer_id, image_request.query, len(attachments),
                    )
                else:
                    await message.answer(
                        "Нашёл результаты, но ВКонтакте не удалось загрузить изображения."
                    )
            except ImageSearchError as exc:
                logger.warning("Image search failed for peer %s: %s", peer_id, exc)
                await message.answer(f"Не удалось выполнить поиск изображений: {exc}")
            return

        # Normal chat replies still require a direct address in group conversations.
        if not is_private and not is_directly_addressed(
            message,
            settings.vk_group_id,
            settings.passive_reply_chance,
        ):
            return

        history = database.get_history(peer_id, settings.context_messages)
        memory_context = database.get_memory_context(peer_id)
        generation_started = asyncio.get_running_loop().time()
        try:
            answer = await ollama.generate(history, memory_context)
        except OllamaError as exc:
            logger.warning("Generation failed for peer %s: %s", peer_id, exc)
            await message.answer(f"Не удалось получить ответ от модели: {exc}")
            return
        except Exception:
            logger.exception("Unexpected generation error in peer %s", peer_id)
            await message.answer("Произошла внутренняя ошибка при генерации ответа.")
            return

        generation_seconds = asyncio.get_running_loop().time() - generation_started
        logger.info(
            "Ollama generation completed: peer=%s duration=%.2fs output_chars=%s",
            peer_id,
            generation_seconds,
            len(answer),
        )
        database.add_assistant_message(peer_id, answer)
        chunks = split_vk_message(answer, settings.max_message_length)
        for index, chunk in enumerate(chunks):
            if index == 0:
                await message.answer(chunk)
            else:
                await bot.api.messages.send(
                    peer_id=peer_id,
                    message=chunk,
                    random_id=random.randint(1, 2**31 - 1),
                )

        logger.info(
            "Replied: peer=%s user=%s name=%s input_chars=%s output_chars=%s",
            peer_id,
            user_id,
            username,
            len(text),
            len(answer),
        )

        # Memory summarization uses the same local model, so run it only after
        # sending the answer and after the conversation has been idle for 10 seconds.
        schedule_memory_refresh(peer_id)
        if not is_private:
            schedule_proactive(peer_id)

    return bot, ollama, logger


def main() -> None:
    bot, ollama, logger = build_bot()
    ok, detail = asyncio.run(ollama.healthcheck())
    if not ok:
        logger.error(detail)
        raise SystemExit(1)
    logger.info(detail)
    logger.info("SpoilernayaAI starting. Press Ctrl+C to stop.")
    bot.run()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nSpoilernayaAI stopped.")
    except (ValueError, RuntimeError) as exc:
        logging.getLogger("spoilernaya").error("%s", exc)
        raise SystemExit(1)
