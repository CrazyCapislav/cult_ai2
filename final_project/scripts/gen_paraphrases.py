"""Шаг 1 синтетических данных: разговорные формулировки вопросов по сценариям (GigaChat).

Для каждого сценария из intents.py модель получает пример вопроса и пишет N разных формулировок
так, как первокурсник написал бы куратору в Telegram. Результат кэшируется в data/synthetic/paraphrases.json:
повторный запуск не вызывает модель для уже готовых сценариев.

Запуск: GIGACHAT_CREDENTIALS=<ключ> GIGACHAT_CA_BUNDLE_FILE=<сертификаты> python gen_paraphrases.py
"""
import json
import os
import sys
from pathlib import Path

from gigachat import GigaChat

sys.path.insert(0, str(Path(__file__).parent))
from intents import INTENTS  # noqa: E402

OUT = Path(__file__).parents[1] / "data" / "synthetic" / "paraphrases.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
MODEL = "GigaChat-3-Pro"

PROMPT = """Ты помогаешь собрать тестовые данные для чат-бота университета.
Напиши {n} разных сообщений, которыми первокурсник мог бы задать куратору в Telegram этот вопрос:
«{seed}»

Требования:
- смысл вопроса тот же, формулировки разные: от вежливых до разговорных и сленговых («завалил», «матан», «долг»);
- часть сообщений — с опечатками, без заглавных букв и знаков препинания, часть — с лишними подробностями о ситуации;
- 1–2 сообщения длинные (2–3 предложения), остальные короткие;
- не используй реальные имена, номера телефонов и адреса.
Верни только JSON-массив строк, без пояснений."""


def n_for(intent):
    return 6 + 2 * intent["weight"]


def main():
    done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    with GigaChat(model=MODEL, verify_ssl_certs=True, timeout=120) as giga:
        for it in INTENTS:
            if it["id"] in done:
                continue
            n = n_for(it)
            items, used = [], 0
            for _ in range(3):  # retry if the model returns broken JSON
                resp = giga.chat({"messages": [{"role": "user", "content": PROMPT.format(n=n, seed=it["seed"])}],
                                  "temperature": 1.0})
                used += resp.usage.total_tokens
                text = resp.choices[0].message.content
                try:
                    arr, _ = json.JSONDecoder().raw_decode(text[text.index("["):])
                    items = [s.strip() for s in arr if isinstance(s, str) and s.strip()]
                    break
                except (ValueError, json.JSONDecodeError):
                    continue
            resp.usage.total_tokens = used
            done[it["id"]] = {"seed": it["seed"], "model": MODEL, "variants": items,
                              "usage": resp.usage.total_tokens}
            OUT.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
            print(it["id"], len(items), "вариантов, токенов", resp.usage.total_tokens, flush=True)
    print("всего вариантов:", sum(len(v["variants"]) for v in done.values()))


if __name__ == "__main__":
    main()
