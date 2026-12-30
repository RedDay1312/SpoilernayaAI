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
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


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

        if text.lower().strip() in {"/clear", "/очистить", "!clear", "!очистить"}:
            database.clear_peer(peer_id)
            await message.answer("Контекст этой беседы очищен.")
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

        # Refresh long-term memory only when enough older messages accumulated.
        # The newest CONTEXT_MESSAGES remain verbatim in the prompt; older messages
        # are compressed once and tracked by through_message_id.
        memory_state = database.get_memory_state(peer_id)
        memory_batch, memory_cutoff = database.get_memory_batch(
            peer_id,
            after_id=int(memory_state["through_message_id"]),
            keep_recent=settings.context_messages,
        )
        if len(memory_batch) >= 8:
            try:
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
                    "Long-term memory updated: peer=%s summarized_messages=%s participants=%s",
                    peer_id,
                    len(memory_batch),
                    len(updated_memory["user_memories"]),
                )
            except OllamaError as exc:
                # A memory failure must not prevent the normal reply.
                logger.warning("Memory update failed for peer %s: %s", peer_id, exc)

        history = database.get_history(peer_id, settings.context_messages)
        memory_context = database.get_memory_context(peer_id)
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

    return bot, ollama, logger


def main() -> None:
    bot, ollama, logger = build_bot()
    ok, detail = asyncio.run(ollama.healthcheck())
    if not ok:
        logger.error(detail)
        raise SystemExit(1)
    logger.info(detail)
    logger.info("SpoilernayaAI starting. Press Ctrl+C to stop.")
    bot.run_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nSpoilernayaAI stopped.")
    except (ValueError, RuntimeError) as exc:
        logging.getLogger("spoilernaya").error("%s", exc)
        raise SystemExit(1)
