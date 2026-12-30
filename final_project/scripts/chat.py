"""Диалог с агентом в терминале.

Берёт код агента из 02_agent.ipynb (разделы 1–3: поиск, промпты, граф) и запускает его без калибровки
и оценки. Итоговая версия v3: словарь и промпт Классификатора v2, порог BM25 — нижняя граница (раздел 4).

Запуск из папки проекта (подробно — в README):
    GIGACHAT_CREDENTIALS=<ключ> GIGACHAT_CA_BUNDLE_FILE=<сертификаты> python scripts/chat.py
Необязательно: GIGACHAT_SCOPE (по умолчанию GIGACHAT_API_PERS), GIGACHAT_LITE_MODEL, GIGACHAT_PRO_MODEL.

Команды: /new — новый диалог (сброс памяти), /debug — показывать найденные фрагменты,
/src — полный текст пунктов, на которые сослался последний ответ, /exit — выход.
Карточки, подтверждённые для куратора, пишутся в chat_queue.jsonl (не в данные проекта).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "02_agent.ipynb"
STOP = "def confirm("          # последняя нужная ячейка: функции ask() и confirm()

cells = json.loads(NB.read_text(encoding="utf-8"))["cells"]
src = []
for c in cells:
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    s = "\n".join(l for l in s.splitlines() if "draw_" not in l)  # схема графа в терминале не нужна
    src.append(s)
    if STOP in s:
        break
else:
    sys.exit(f"в {NB.name} не найдена ячейка с {STOP!r}")

code = "\n\n".join(src).replace("data/prepared/curator_queue.jsonl", "chat_queue.jsonl")
ns = {}
import os
os.chdir(ROOT)
print("Загружаю агента…")
exec(compile(code, str(NB), "exec"), ns)
ns["THRESHOLD"] = ns["THRESHOLD_FLOOR"]
# если в аккаунте GigaChat другие названия моделей, их можно задать переменными окружения
ns["LITE"] = os.environ.get("GIGACHAT_LITE_MODEL", ns["LITE"])
ns["PRO"] = os.environ.get("GIGACHAT_PRO_MODEL", ns["PRO"])
print(f"Модели: Классификатор — {ns['LITE']}, Консультант — {ns['PRO']}")
ns["CFG"].update(expand=True, cls_prompt=ns["CLASSIFIER_PROMPT_V2"])
ask, confirm = ns["ask"], ns["confirm"]


def show(r, debug):
    print(f"  [{r['action']}] {r.get('text') or ''}")
    if r.get("sources"):
        print("  Источники:", ", ".join(r["sources"]))
    if debug:
        if r.get("cls"):
            print("  Классификатор:", json.dumps(r["cls"], ensure_ascii=False))
        for f in r.get("fragments", [])[:5]:
            print(f"    {f['id']:<12} {f['score']:5.1f}  {f['text'][:90]}")


KB = ns["kb"].set_index("id")
n, debug, last = 1, False, []
print("Готово. Пишите вопрос; /new — новый диалог, /debug — фрагменты поиска, /src — текст пунктов из ответа, "
      "/exit — выход.\n")
while True:
    try:
        q = input("Вы: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not q:
        continue
    if q == "/exit":
        break
    if q == "/new":
        n += 1
        print("  (новый диалог)\n")
        continue
    if q == "/src":
        if not last:
            print("  (в последнем ответе нет ссылок)\n")
        for sid in last:
            row = KB.loc[sid] if sid in KB.index else None
            print(f"  [{sid}] " + (f"{row['doc']}, {'' if str(row['point']).startswith('ст.') else 'п. '}{row['point']}\n  {row['text']}" if row is not None else "нет в базе"))
            print()
        continue
    if q == "/debug":
        debug = not debug
        print(f"  (отладка {'вкл' if debug else 'выкл'})\n")
        continue
    thread = f"chat-{n}"
    r = ask(q, thread)
    if r["action"].startswith("handoff"):
        print("  [handoff] Агент хочет передать вопрос куратору. Причина:", r["reason"])
        if debug:
            show(r, True)
        d = input("  Отправить карточку куратору? [y/n]: ").strip().lower()
        r = confirm(thread, "approve" if d.startswith(("y", "д", "l")) else "reject")
    show(r, debug)
    last = r.get("sources") or []
    print()
