from __future__ import annotations

import asyncio
import logging
import random
import re
import sys

from vkbottle.bot import Bot, Message

from config import load_settings
from core.database import ChatDatabase
from core.ollama_client import NO_REPLY, OllamaClient, OllamaError
from core.reactions import ChatParticipation, is_directly_addressed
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
    chat_participation = ChatParticipation(20, 30)

    async def refresh_memory_after_idle(peer_id: int) -> None:
        """Update long-term memory only after the current conversation becomes idle."""
        try:
            # The task is cancelled and restarted whenever a new message arrives.
            await asyncio.sleep(10.0)

            memory_context = database.get_memory_context(peer_id)
            memory_batch, memory_cutoff = database.get_memory_batch(
                peer_id,
                after_id=int(memory_context["through_message_id"]),
                keep_recent=settings.context_messages,
            )
            if len(memory_batch) < 8:
                return

            updated_memory = await ollama.update_memory(
                previous_summary=str(memory_context["summary"]),
                messages=memory_batch,
                existing_user_memories=memory_context["participants"],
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
            current.cancel()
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

        pending_memory_task = memory_refresh_tasks.get(peer_id)
        if pending_memory_task is not None and not pending_memory_task.done():
            pending_memory_task.cancel()

        if text.lower().strip() in {"/clear", "/очистить", "!clear", "!очистить"}:
            chat_participation.reset(peer_id)
            database.clear_peer(peer_id)
            await message.answer("Контекст этой беседы очищен.")
            return

        spontaneous_reply = False
        if not is_private:
            if is_directly_addressed(message, settings.vk_group_id):
                chat_participation.reset(peer_id)
            else:
                spontaneous_reply = chat_participation.should_join(peer_id)
                if not spontaneous_reply:
                    schedule_memory_refresh(peer_id)
                    return

        history = database.get_history(peer_id, settings.context_messages)
        memory_context = database.get_memory_context(peer_id)
        generation_started = asyncio.get_running_loop().time()
        try:
            answer = await ollama.generate(
                history,
                memory_context,
                spontaneous=spontaneous_reply,
            )
        except OllamaError as exc:
            logger.warning("Generation failed for peer %s: %s", peer_id, exc)
            await message.answer(f"Не удалось получить ответ от модели: {exc}")
            schedule_memory_refresh(peer_id)
            return
        except Exception:
            logger.exception("Unexpected generation error in peer %s", peer_id)
            await message.answer("Произошла внутренняя ошибка при генерации ответа.")
            schedule_memory_refresh(peer_id)
            return

        generation_seconds = asyncio.get_running_loop().time() - generation_started
        if spontaneous_reply and answer == NO_REPLY:
            logger.info("Stayed silent: no natural chat entry point in peer=%s", peer_id)
            schedule_memory_refresh(peer_id)
            return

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
