"""Собирает ноутбук 03_economics.ipynb (этап 6 проекта: экономика и окупаемость)."""
from pathlib import Path

import nbformat as nbf

C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Итоговый проект. Этап 6: экономика и окупаемость

Расчёт для **внедрения в одном вузе**: ассистент отвечает первокурсникам вместо кураторов там, где ответ есть
в документах. Все исходные значения собраны в таблице ниже с указанием источника:
**измерено** — на прототипе (этап 5) или в журнале (этап 2–3); **прайс** — тариф Cloud.ru Foundation Models
(редакция 261229, без НДС); **ЛР7** — значения, проверенные в лабораторной работе 7; **допущение** — оценка автора.
""")

code("""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

usage = json.load(open("data/prepared/agent_usage.json", encoding="utf-8"))
ev = pd.read_csv("data/prepared/agent_eval.csv")
ev = ev[(ev.set == "тестовый набор") & (ev.version == "v3")]          # итоговая версия агента на тестовом наборе
log = pd.read_csv("data/prepared/curator_requests_clean.csv")

# ---- цены, ₽ за 1 млн токенов (Cloud.ru, редакция 261229, без НДС)
PRICE = {"pro_in": 59.86, "pro_out": 144.58, "lite_in": 10.00, "lite_out": 10.00, "emb": 2.72}
OVERHEAD = 3            # повторные вызовы, прогоны тестового набора, рост истории (верхняя граница задания, ЛР7)

# ---- время и ставки
CURATOR_RUB_MIN = 600 / 60                       # час куратора с взносами 600 ₽ (ЛР7: рыночная проверка 589 ₽)
NDFL, CONTRIB = 0.13, 0.15
EMP = 1 / (1 - NDFL) * (1 + CONTRIB)              # затраты работодателя / зарплата на руки (ЛР7)
NET = {"ml": 227_000, "it": 200_000, "backend": 251_000, "curator": 65_000}   # медианы на руки, СПб (ЛР7)
COST = {k: round(v * EMP, -2) for k, v in NET.items()}
""")

code("""
rules = log[log.category == "правила"]
IN = lambda d, m: d[f"{m}_in"] + d[f"{m}_cached"]     # кэшированные токены считаем как обычные входные: в прайсе Cloud.ru скидки нет
tok = usage["per_dialog_all"]
share_resolved = ((ev.got == "answer") & ev.action_ok & (ev.must_ok != False)).mean()   # верный ответ без куратора
inputs = pd.DataFrame([
    ["Цена GigaChat 3 Pro: вход / выход", f"{PRICE['pro_in']} / {PRICE['pro_out']} ₽ за 1 млн", "прайс"],
    ["Цена GigaChat3-10B (Lightning): вход / выход", f"{PRICE['lite_in']} / {PRICE['lite_out']} ₽ за 1 млн", "прайс"],
    ["Токены лёгкой модели на диалог: вход (в т. ч. кэш) / выход", f"{IN(tok, 'lite'):.0f} ({tok['lite_cached']:.0f}) / {tok['lite_out']:.0f}", "измерено (агент)"],
    ["Токены GigaChat 3 Pro на диалог: вход (в т. ч. кэш) / выход", f"{IN(tok, 'pro'):.0f} ({tok['pro_cached']:.0f}) / {tok['pro_out']:.0f}", "измерено (агент)"],
    ["Доля вопросов, закрытых агентом верно (без куратора)", f"{share_resolved:.0%}", "измерено (тест, 60 вопросов)"],
    ["Накладные расходы на модель", f"× {OVERHEAD}", "ЛР7 / задание"],
    ["Час куратора с взносами", "600 ₽", "ЛР7"],
    ["Время куратора на вопрос по правилам", f"{rules.curator_minutes.mean():.1f} мин", "журнал (синтетический)"],
    ["Обращений на студента в год", f"{len(log) / 400:.1f}", "журнал (синтетический)"],
], columns=["Параметр", "Значение", "Источник"])
inputs
""")

md("""
## 6.1. Стоимость одного вызова и одного диалога

Стоимость вызова = ((входные токены × цена входа за 1 млн) + (выходные токены × цена выхода за 1 млн)) / 1 000 000
""")

code("""
def call_cost(t_in, t_out, p_in, p_out):
    return (t_in * p_in + t_out * p_out) / 1_000_000

ans = usage["per_dialog_answered"]
rows = [
    ("Классификатор (GigaChat3-10B)", IN(ans, "lite"), ans["lite_out"], PRICE["lite_in"], PRICE["lite_out"]),
    ("Консультант (GigaChat 3 Pro)", IN(ans, "pro"), ans["pro_out"], PRICE["pro_in"], PRICE["pro_out"]),
]
calls = pd.DataFrame([{"вызов": n, "вход, ток.": i, "выход, ток.": o,
                       "стоимость, ₽": call_cost(i, o, pi, po)} for n, i, o, pi, po in rows])
dialog_answer = calls["стоимость, ₽"].sum()
dialog_avg = call_cost(IN(tok, "lite"), tok["lite_out"], PRICE["lite_in"], PRICE["lite_out"]) + \\
             call_cost(IN(tok, "pro"), tok["pro_out"], PRICE["pro_in"], PRICE["pro_out"])
TASK_COST = dialog_avg * OVERHEAD                       # средняя стоимость обработки одного вопроса
display(calls.round(5))
print(f"Диалог с ответом: {dialog_answer:.4f} ₽; средний диалог (с учётом шаблонов и передач): {dialog_avg:.4f} ₽")
print(f"С накладными × {OVERHEAD}: {TASK_COST:.3f} ₽ за вопрос")
""")

md("""
## 6.2. Ценность одной задачи

Задача — вопрос студента. Экономия появляется, только если агент **верно ответил сам** и вопрос не дошёл до
куратора. Передачи куратору экономии не дают (консервативно: карточку с найденными пунктами не учитываем).
""")

code("""
minutes_saved = rules.curator_minutes.mean()
VALUE = share_resolved * minutes_saved * CURATOR_RUB_MIN
NET_TASK = VALUE - TASK_COST
print(f"Доля вопросов, закрытых агентом верно: {share_resolved:.0%}")
print(f"Экономия на вопрос: {share_resolved:.2f} × {minutes_saved:.1f} мин × {CURATOR_RUB_MIN:.0f} ₽/мин = {VALUE:.2f} ₽")
print(f"Чистая выгода на вопрос: {VALUE:.2f} − {TASK_COST:.3f} = {NET_TASK:.2f} ₽")
""")

md("""
## 6.3. Статические и разовые затраты

**Разовые** — доведение прототипа до пилота за 3 месяца (команда из ЛР6 на этапе «через 3 месяца»).
**Ежемесячные** — хостинг и поддержка: обновление базы при новых редакциях положений и выборочная проверка
ответов куратором.
""")

code("""
ONE_OFF = pd.DataFrame([
    ["Инженер по ИИ: граф, промпты, поиск", 1.0, COST["ml"]],
    ["Системный аналитик: разбор положений, разметка", 0.5, COST["it"]],
    ["Разработчик серверной части: бот, база, журнал", 0.5, COST["backend"]],
    ["Продуктовый менеджер: согласование с вузом", 0.25, COST["it"]],
    ["Специалист по оценке ответов (куратор)", 0.25, COST["curator"]],
], columns=["роль", "ставка", "затраты работодателя в месяц"])
MONTHS_DEV = 3
ONE_OFF["за 3 месяца"] = ONE_OFF.ставка * ONE_OFF["затраты работодателя в месяц"] * MONTHS_DEV
ONE_OFF_TOTAL = ONE_OFF["за 3 месяца"].sum()

STATIC = pd.DataFrame([
    ["Хостинг: виртуальная машина и управляемая PostgreSQL", "допущение", 15_000],
    ["Обновление базы документов: 0,1 ставки аналитика", "ЛР7", 0.1 * COST["it"]],
    ["Выборочная проверка ответов: 0,05 ставки куратора", "допущение", 0.05 * COST["curator"]],
], columns=["статья", "источник", "₽ в месяц"])
STATIC_TOTAL = STATIC["₽ в месяц"].sum()
display(ONE_OFF.round({"затраты работодателя в месяц": 0, "за 3 месяца": 0})); print(f"Разовые затраты: {ONE_OFF_TOTAL:,.0f} ₽".replace(",", " "))
display(STATIC.round(0)); print(f"Статические затраты: {STATIC_TOTAL:,.0f} ₽ в месяц".replace(",", " "))
""")

md("""
## 6.4. Сколько задач нужно, чтобы решение окупилось

- задач в месяц, чтобы покрыть статические затраты = статические затраты / чистая выгода на задачу;
- задач, чтобы вернуть разовые затраты = разовые затраты / чистая выгода на задачу (сверх задач на покрытие
  статических затрат).
""")

code("""
TASKS_MONTH_BE = STATIC_TOTAL / NET_TASK
TASKS_ONE_OFF = ONE_OFF_TOTAL / NET_TASK
per_student_month = len(log) / 400 / 10                     # обращений на студента в месяц учебного года
print(f"Задач в месяц для покрытия статических затрат: {TASKS_MONTH_BE:,.0f}".replace(",", " "))
print(f"Задач для возврата разовых затрат: {TASKS_ONE_OFF:,.0f}".replace(",", " "))
print(f"Это ≈ {TASKS_MONTH_BE / per_student_month:,.0f}".replace(",", " ") + " первокурсников, если они задают вопросы с частотой журнала")
""")

code("""
students = np.array([400, 1000, 2000, 3000, 5000, 10000])
tasks = students * per_student_month
profit = tasks * NET_TASK - STATIC_TOTAL
payback = np.where(profit > 0, ONE_OFF_TOTAL / np.where(profit > 0, profit, 1), np.nan)
scen = pd.DataFrame({"первокурсников": students, "вопросов в месяц": tasks.round(0),
                     "результат в месяц, ₽": profit.round(0),
                     "окупаемость разовых затрат, мес.": np.round(payback, 1)})
scen
""")

code("""
fig, ax = plt.subplots(figsize=(7.5, 3))
x = np.linspace(0, 15000, 200)
ax.plot(x, x * per_student_month * NET_TASK - STATIC_TOTAL, color="#2a6fdb", label="результат в месяц")
ax.axhline(0, color="#9aa0a6", lw=0.8)
be = TASKS_MONTH_BE / per_student_month
ax.axvline(be, color="#e8743b", ls="--"); ax.text(be + 200, ax.get_ylim()[0] * 0.6, f"≈ {be:,.0f} студентов".replace(",", " "), color="#e8743b")
ax.set_xlabel("первокурсников, пользующихся ассистентом"); ax.set_ylabel("₽ в месяц")
ax.set_title("Ежемесячный результат внедрения в зависимости от числа студентов", fontsize=10)
plt.tight_layout(); plt.savefig("figures/econ_be.png", dpi=200); plt.show()
""")

md("""
Вывод: ежемесячные затраты покрываются примерно при 4,1 тыс. первокурсников, а разовые затраты возвращаются
примерно за 2,5 года только при 10 тыс. — это масштаб крупного вуза или продукта для нескольких вузов (ЛР7).

## 6.5. Чувствительность

Каждое допущение меняется отдельно; показано, сколько студентов нужно для покрытия статических затрат.
""")

code("""
def students_needed(resolved=share_resolved, minutes=minutes_saved, overhead=OVERHEAD, static=STATIC_TOTAL, freq=per_student_month):
    net = resolved * minutes * CURATOR_RUB_MIN - dialog_avg * overhead
    return static / net / freq

sens = pd.DataFrame([
    ["базовый расчёт", students_needed()],
    ["доля верных ответов 50 %", students_needed(resolved=0.5)],
    ["доля верных ответов 85 %", students_needed(resolved=0.85)],
    ["время куратора 5 мин", students_needed(minutes=5)],
    ["время куратора 15 мин", students_needed(minutes=15)],
    ["накладные × 1", students_needed(overhead=1)],
    ["цены модели × 3", students_needed(overhead=OVERHEAD * 3)],
    ["вопросов на студента в 2 раза больше", students_needed(freq=per_student_month * 2)],
    ["поддержка без аналитика (только хостинг)", students_needed(static=15_000 + 0.05 * COST["curator"])],
], columns=["вариант", "студентов для покрытия статических затрат"]).round(0)
sens
""")

code("""
res = {"dialog_answer": dialog_answer, "dialog_avg": dialog_avg, "task_cost": TASK_COST, "share_resolved": float(share_resolved),
       "minutes_saved": float(minutes_saved), "value": VALUE, "net_task": NET_TASK, "one_off": float(ONE_OFF_TOTAL),
       "static": float(STATIC_TOTAL), "tasks_month_be": TASKS_MONTH_BE, "tasks_one_off": TASKS_ONE_OFF,
       "per_student_month": per_student_month, "students_be": TASKS_MONTH_BE / per_student_month,
       "calls": calls.to_dict("records"), "one_off_rows": ONE_OFF.to_dict("records"), "static_rows": STATIC.to_dict("records"),
       "scen": scen.to_dict("records"), "sens": sens.to_dict("records"), "cost": COST}
json.dump(res, open("data/prepared/econ_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print("сохранено")
""")

out = Path(__file__).parents[1] / "03_economics.ipynb"
if __name__ == "__main__":
    nb = nbf.v4.new_notebook(cells=C, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                "language_info": {"name": "python"}})
    nbf.write(nb, out)
    print("written", len(C), "cells")
