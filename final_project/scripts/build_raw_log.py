"""Шаг 2 синтетических данных: «сырой» журнал обращений первокурсников к кураторам за 2025/26 учебный год.

Журнал имитирует выгрузку из трёх каналов (чат в Telegram, почта, сообщения в ИСУ) и содержит дефекты,
типичные для таких выгрузок. Все параметры ниже — допущения автора; генерация детерминирована (SEED).

Выход:
  data/raw/curator_requests_raw.csv — журнал в том виде, в каком его выгрузили бы из каналов;
  data/synthetic/log_truth.csv      — сценарий (intent) каждого сообщения: известен только потому,
                                      что данные синтетические; используется как разметка тестового набора.
"""
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from intents import INTENTS  # noqa: E402

ROOT = Path(__file__).parents[1]
SEED = 2026
rng = np.random.default_rng(SEED)
random.seed(SEED)

# ---------- параметры (допущения)
N_STUDENTS = 400                     # первокурсники одного потока
N_CURATORS = 4
MONTH_WEIGHT = {9: 0.8, 10: 0.6, 11: 0.6, 12: 1.0, 1: 2.2, 2: 1.8, 3: 1.0, 4: 0.6, 5: 0.8, 6: 2.0}
N_BASE = 900                         # сообщений до внесения дефектов
CHANNELS = {"telegram": 0.7, "email": 0.2, "isu": 0.1}
P_EXACT_DUP = 0.05                   # одна и та же запись выгружена дважды
P_DOUBLE_SEND = 0.03                 # студент отправил то же сообщение повторно через минуту
P_EMPTY = 0.02                       # стикер, фото или пустое сообщение
P_PII = 0.08                         # в тексте личные данные (почта, телефон, ФИО, номер ИСУ)
P_LONG = 0.01                        # пересланный длинный фрагмент документа
P_NO_LABEL = 0.08                    # куратор не поставил категорию
P_BAD_MINUTES = 0.02                 # ошибка ввода затраченного времени (0 или 999)

LABEL_VARIANTS = {                   # как одна категория записана разными кураторами
    "правила": ["правила", "Правила", "правила ", "ПРАВИЛА", "rules"],
    "уточнение": ["уточнение", "Уточнение", "нужна группа"],
    "личный": ["личный", "Личный", "personal", "личное"],
    "нет в базе": ["нет в базе", "Нет в базе", "другое"],
    "вне темы": ["вне темы", "Вне темы", "оффтоп"],
}
NAMES = ["Иванов Пётр", "Смирнова Анна", "Кузнецов Илья", "Попова Мария", "Соколов Артём", "Лебедева Ольга"]

paraphrases = json.loads((ROOT / "data" / "synthetic" / "paraphrases.json").read_text(encoding="utf-8"))
pa_text = (ROOT / "data" / "raw" / "fz273_st58.txt").read_text(encoding="utf-8")


def random_ts():
    months = list(MONTH_WEIGHT)
    p = np.array([MONTH_WEIGHT[m] for m in months]); p = p / p.sum()
    m = int(rng.choice(months, p=p))
    year = 2025 if m >= 9 else 2026
    day = int(rng.integers(1, 29))
    hw = np.array([1, 1, 1, 1, 1, 1, 2, 3, 5, 7, 8, 8, 8, 8, 8, 8, 8, 8, 9, 10, 10, 9, 6, 3], float)
    hour = int(rng.choice(range(24), p=hw / hw.sum()))
    return datetime(year, m, day, hour, int(rng.integers(0, 60)), int(rng.integers(0, 60)))


def fmt_ts(ts, channel):
    if channel == "telegram":
        return ts.strftime("%Y-%m-%d %H:%M:%S")
    if channel == "email":
        return ts.strftime("%d.%m.%Y %H:%M")
    return str(int(ts.timestamp()))                         # ИСУ отдаёт unix-время


def add_pii(text):
    kind = rng.integers(0, 4)
    if kind == 0:
        return text + f" Моя почта student{rng.integers(100, 999)}@niuitmo.ru"
    if kind == 1:
        return text + f" Телефон +7 9{rng.integers(10, 99)} {rng.integers(100, 999)}-{rng.integers(10, 99)}-{rng.integers(10, 99)}"
    if kind == 2:
        return f"Это {random.choice(NAMES)} из группы К31{rng.integers(10, 40)}. " + text
    return text + f" (мой ИСУ {rng.integers(400000, 499999)})"


weights = np.array([it["weight"] for it in INTENTS], float); weights /= weights.sum()
rows, truth = [], []
students = [f"u{n:04d}" for n in rng.permutation(N_STUDENTS)]
for i in range(N_BASE):
    it = INTENTS[rng.choice(len(INTENTS), p=weights)]
    text = random.choice(paraphrases[it["id"]]["variants"])
    ts = random_ts()
    ch = rng.choice(list(CHANNELS), p=list(CHANNELS.values()))
    session = ts.month in (1, 2, 6)
    delay_h = float(np.round(rng.lognormal(np.log(6 if session else 3), 0.9), 1))
    minutes = float(np.round(it["minutes"] * rng.lognormal(0, 0.35), 0))
    label = random.choice(LABEL_VARIANTS[it["cat"]])
    if rng.random() < P_PII:
        text = add_pii(text)
    if rng.random() < P_LONG:
        text = text + " Вот что я нашёл: " + pa_text.replace("\n", " ")[:1800]
    if rng.random() < P_EMPTY:
        text = random.choice(["", "[стикер]", "[фото]", "  "])
    if rng.random() < P_NO_LABEL:
        label = None
    if rng.random() < P_BAD_MINUTES:
        minutes = random.choice([0.0, 999.0])
    rows.append(dict(msg_id=None, user_id=random.choice(students), created=fmt_ts(ts, ch), channel=ch, text=text,
                     category=label, curator=f"c{rng.integers(1, N_CURATORS + 1)}", reply_delay_h=delay_h,
                     curator_minutes=minutes, _ts=ts, _intent=it["id"]))

# дефекты на уровне строк
extra = []
for r in rows:
    if rng.random() < P_DOUBLE_SEND:                       # повторная отправка через минуту
        ts2 = r["_ts"] + timedelta(minutes=1)
        extra.append({**r, "created": fmt_ts(ts2, r["channel"]), "_ts": ts2})
rows += extra
rows.sort(key=lambda r: r["_ts"])
for n, r in enumerate(rows, 1):
    r["msg_id"] = n
dups = [dict(r) for r in rows if rng.random() < P_EXACT_DUP]  # повторная выгрузка той же записи
rows += dups
order = rng.permutation(len(rows))                           # выгрузки склеены без сортировки
rows = [rows[k] for k in order]

df = pd.DataFrame(rows)
(ROOT / "data" / "raw").mkdir(parents=True, exist_ok=True)
df.drop(columns=["_ts", "_intent"]).to_csv(ROOT / "data" / "raw" / "curator_requests_raw.csv", index=False, encoding="utf-8")
df[["msg_id", "_intent"]].drop_duplicates("msg_id").rename(columns={"_intent": "intent"}).sort_values("msg_id") \
    .to_csv(ROOT / "data" / "synthetic" / "log_truth.csv", index=False, encoding="utf-8")
print("строк в сырой выгрузке:", len(df), "| уникальных msg_id:", df.msg_id.nunique())
