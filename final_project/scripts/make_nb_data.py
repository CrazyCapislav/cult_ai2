"""Собирает ноутбук 01_data.ipynb (этапы 2–3 проекта) из ячеек ниже."""
from pathlib import Path

import nbformat as nbf

C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Итоговый проект. Этапы 2–3: сбор, анализ и подготовка данных

**Проект:** ИИ-ассистент первокурсника — отвечает на вопросы о промежуточной аттестации и академической
задолженности со ссылкой на пункт документа, а вопросы без ответа в документах передаёт куратору.

Для решения нужны два набора данных:

| Набор | Источник | Зачем |
|---|---|---|
| **A. База знаний** | реальные документы: Положение ИТМО о ТК, ПА и ППА (СМК-ППТКПАППА-321-01-20) и ст. 58 Федерального закона № 273-ФЗ | из неё Поисковик берёт пункты, на которые ссылается ответ |
| **B. Журнал обращений к кураторам** | **синтетический**: формулировки вопросов сгенерированы GigaChat-3-Pro по 33 сценариям, журнал и его дефекты собраны скриптом `scripts/build_raw_log.py` с явными параметрами | показывает, какие вопросы задают, сколько времени тратят кураторы и какую долю можно автоматизировать; из него берётся тестовый набор для агента |

Реальный журнал обращений содержит личные данные студентов и в открытом доступе отсутствует, поэтому набор B
синтетический. Насколько он соответствует реальности — в разделе B.6.
""")

code("""
import re
import json
import collections
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymupdf

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 200)
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

DATA = Path("data")
RAW, PREP, FIG = DATA / "raw", DATA / "prepared", Path("figures")
PREP.mkdir(parents=True, exist_ok=True); FIG.mkdir(exist_ok=True)
C_MAIN, C_ACC, C_GRAY = "#2a6fdb", "#e8743b", "#9aa0a6"
""")

# ---------------------------------------------------------------- A
md("""
# Часть A. База знаний из реальных документов

## A.1. Загрузка

Положение скачано с сайта ИТМО (https://edu.itmo.ru/files/274) в формате PDF; ст. 58 — из СПС «КонсультантПлюс»
(редакция закона от 02.12.2026). Сырая форма набора A — текст PDF по страницам в том виде, в каком его отдаёт
извлечение текста: одна строка таблицы = одна страница.
""")

code("""
doc = pymupdf.open(RAW / "itmo_polozhenie_PA_321-01-20.pdf")
pages = pd.DataFrame({"page": range(1, len(doc) + 1), "text": [p.get_text() for p in doc]})
pages["n_chars"] = pages.text.str.len()
pages["n_lines"] = pages.text.str.count("\\n")
print("Страниц:", len(pages), "| символов всего:", pages.n_chars.sum())
pages.head(3)
""")

code("""
st58_raw = (RAW / "fz273_st58.txt").read_text(encoding="utf-8").splitlines()
st58 = pd.DataFrame([{"part": int(m.group(1)), "text": m.group(2).strip()}
                     for l in st58_raw if (m := re.match(r"^(\\d{1,2})\\. (.+)", l))])
print("Частей ст. 58:", len(st58))
st58.head(3)
""")

md("""
## A.2. Анализ сырых данных

Проверим, что именно отдаёт PDF: пустые страницы, повторяющиеся строки (колонтитулы), строки из одного слова
(следствие выравнивания по ширине), служебные символы маркеров списков, нумерацию пунктов.
""")

code("""
lines = [l.strip() for t in pages.text for l in t.split("\\n")]
nonempty = [l for l in lines if l]
freq = collections.Counter(nonempty)

summary = {
    "страниц без текстового слоя": int((pages.n_chars < 20).sum()),
    "непустых строк": len(nonempty),
    "строк из одного слова": sum(len(l.split()) == 1 for l in nonempty),
    "строк, повторяющихся на ≥ 40 страницах (колонтитул)": sum(c >= 40 for c in freq.values()),
    "символов маркера списка U+F0B7": sum(l.count("\\uf0b7") for l in nonempty),
    "страниц приложений и листов согласования": int(pages.text.str.contains("Приложение \\\\d|ЛИСТ СОГЛАСОВАНИЯ|ЛИСТ УЧЕТА", regex=True).sum()),
}
display(pd.Series(summary, name="значение").to_frame())
print("Самые частые строки:")
for l, c in freq.most_common(6):
    print(f"{c:>3} × {l}")
""")

code("""
APP_PAGE = int(pages[pages.text.str.contains(r"^\\s*Приложение 1\\s*$", regex=True, flags=re.M)].page.min())
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.bar(pages.page, pages.n_chars, color=[C_GRAY if p < 2 or p >= APP_PAGE else C_MAIN for p in pages.page])
ax.set_xlabel("страница PDF"); ax.set_ylabel("символов")
ax.set_title(f"Объём текста по страницам\\nсерым: стр. 1 без текстового слоя и стр. {APP_PAGE}–{len(pages)} — приложения и листы согласования", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "kb_pages.png", dpi=200); plt.show()
""")

code("""
point_re = re.compile(r"^(\\d)\\.(\\d{1,2})\\.?(?:\\s+|$)")
found = [m.group(1) + "." + m.group(2) for l in nonempty if (m := point_re.match(l))]
dup_ids = [k for k, v in collections.Counter(found).items() if v > 1]
print("Строк, начинающихся с номера пункта:", len(found))
print("Номера, встречающиеся больше одного раза:", dup_ids)
""")

md("""
**Выводы по сырому набору A.**

- Страница 1 (титульный лист) — изображение без текстового слоя; распознавать её не нужно: на ней нет норм.
- На каждой из 44 страниц повторяется колонтитул из 5 строк и номер страницы — они попадут в каждый фрагмент
  и исказят поиск, если их не удалить.
- Треть строк состоит из одного слова: PDF разбивает выровненный по ширине текст на слова. Пункт приходится
  собирать из строк заново.
- 26 из 45 страниц — приложения (бланки заявлений, протоколов, выписок) и листы согласования. Это не нормы:
  в базе знаний они дали бы ложные совпадения по словам «комиссия», «пересдача», а на листе согласования есть
  ФИО сотрудников. У приложений своя нумерация («Приложение 7.1»), которую при наивном разбиении текста по
  номерам легко принять за пункт 7.1.
- Пять пунктов (6.7, 6.18, 7.16, 7.25, 7.60) начинаются строкой, где стоит только номер, — регулярное
  выражение должно это учитывать, иначе пункт приклеится к предыдущему.
- В тексте 57 символов U+F0B7 — маркеры списка из шрифта Symbol, в тексте они выглядят как мусор.
""")

md("""
## A.3. Проблемы качества и очистка

Очистка выполняется последовательно; после каждого шага видно, что изменилось.
""")

code("""
HEADER = {l for l, c in freq.items() if c >= 40}           # колонтитул
PAGE_NO = re.compile(r"^\\d{1,2}$")

def clean_page(text):
    out = []
    for l in text.split("\\n"):
        s = l.strip()
        if s in HEADER or PAGE_NO.match(s):
            continue
        out.append(s)
    return out

body_lines = []
for p, t in zip(pages.page, pages.text):
    if p == 1:
        continue
    body_lines += [(p, l) for l in clean_page(t)]

# 1) отрезаем приложения и служебные листы: всё, что после последнего пункта раздела 8
start = next(i for i, (p, l) in enumerate(body_lines) if l.startswith("1. Назначение и область применения") and p > 2)
end = next(i for i, (p, l) in enumerate(body_lines) if re.match(r"^Приложение 1\\s*$", l))
main = body_lines[start:end]
print("Строк до очистки:", len(body_lines), "| после удаления колонтитулов и приложений:", len(main))
""")

code("""
SECTION_RE = re.compile(r"^(\\d)\\. ([А-ЯЁ][^.]{3,80})$")

def is_heading(k, rows):
    # заголовок подраздела: короткая строка без номера, после завершённого предложения, перед новым пунктом
    l = rows[k][1]
    if not l or re.match(r"^\\d", l) or len(l) > 90 or not l[0].isupper():
        return False
    prev = next((rows[j][1] for j in range(k - 1, -1, -1) if rows[j][1]), "")
    nxt = next((rows[j][1] for j in range(k + 1, len(rows)) if rows[j][1]), "")
    return prev.endswith((".", ";", ")")) and bool(point_re.match(nxt))

records, cur, section, subsection = [], None, None, None
for k, (p, l) in enumerate(main):
    if not l:
        continue
    if (m := SECTION_RE.match(l)):
        section, subsection, cur = f"{m.group(1)}. {m.group(2).strip()}", None, None
        continue
    if is_heading(k, main):
        subsection = l.strip()
        continue
    if (m := point_re.match(l)):
        cur = {"point": m.group(1) + "." + m.group(2), "section": section, "subsection": subsection,
               "page": p, "parts": [l[m.end():]]}
        records.append(cur)
    elif cur is not None:
        cur["parts"].append(l)
    elif section and section.startswith("3."):
        records.append({"point": None, "section": section, "subsection": None, "page": p, "parts": [l]})

print("Пунктов найдено:", sum(r["point"] is not None for r in records))
print("Подразделы:", sorted({r["subsection"] for r in records if r["subsection"]}))
""")

md("""
Раздел 3 «Термины и определения» не пронумерован: каждый термин начинается с маркера U+F0B7. Его разбиваем по
маркерам — один термин = один фрагмент. Затем склеиваем строки пункта, убираем маркеры и лишние пробелы.
""")

code("""
def join_text(parts):
    t = " ".join(parts)
    t = t.replace("\\uf0b7", "•")
    t = re.sub(r"(\\w)- (\\w)", r"\\1\\2", t)            # перенос слова по слогам
    t = re.sub(r"\\s+", " ", t).strip()
    return t

terms_text = join_text([x for r in records if r["point"] is None for x in r["parts"]])
terms = [t.strip() for t in terms_text.split("•") if t.strip()]
kb_terms = pd.DataFrame({
    "id": [f"itmo-term-{i + 1}" for i in range(len(terms))],
    "point": "термин", "section": "3. Термины и определения", "subsection": None, "text": terms})

kb_points = pd.DataFrame([{"id": f"itmo-{r['point']}", "point": r["point"], "section": r["section"],
                           "subsection": r["subsection"], "page": r["page"], "text": join_text(r["parts"])}
                          for r in records if r["point"] is not None])
print("Терминов:", len(kb_terms), "| пунктов:", len(kb_points))
kb_points.sample(3, random_state=1)
""")

code("""
# Проверка полноты: пропуски в нумерации внутри каждого раздела
gaps = []
for sec, g in kb_points.assign(a=kb_points.point.str.split(".").str[0].astype(int),
                               b=kb_points.point.str.split(".").str[1].astype(int)).groupby("a"):
    missing = sorted(set(range(1, g.b.max() + 1)) - set(g.b))
    if missing:
        gaps.append((sec, missing))
print("Пропуски нумерации:", gaps or "нет")
print("Дубли id:", kb_points.id[kb_points.id.duplicated()].tolist() or "нет")
print("Пустые пункты:", kb_points[kb_points.text.str.len() < 5].point.tolist() or "нет")
""")

code("""
# Ст. 58: каждая часть — отдельный фрагмент; части 4, 9, 10 касаются школ и семейного образования
st58["id"] = "fz58-" + st58.part.astype(str)
st58["applies_to_vo"] = ~st58.part.isin([4, 9, 10])
kb_fz = st58[st58.applies_to_vo].assign(point="ст. 58 ч. " + st58.part.astype(str),
                                        section="Федеральный закон № 273-ФЗ, ст. 58", subsection=None)
print("Частей ст. 58 в базе:", len(kb_fz), "из", len(st58), "(исключены ч. 4, 9, 10 — только для школ)")
""")

md("""
### Почти одинаковые пункты

В положении часть норм повторяется почти дословно для разных этапов (ПА, ППА1, ППА2) — например, о блокировке
ведомости. Найдём такие пары по косинусной близости TF-IDF.
""")

code("""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

kb = pd.concat([kb_points.assign(doc="Положение ИТМО"), kb_terms.assign(doc="Положение ИТМО"),
                kb_fz[["id", "point", "section", "subsection", "text"]].assign(doc="273-ФЗ")], ignore_index=True)
tf = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit_transform(kb.text)
sim = cosine_similarity(tf); np.fill_diagonal(sim, 0)
pairs = [(kb.id[i], kb.id[j], round(sim[i, j], 3)) for i in range(len(kb)) for j in range(i + 1, len(kb)) if sim[i, j] >= 0.9]
pd.DataFrame(pairs, columns=["пункт 1", "пункт 2", "сходство"])
""")

md("""
Почти одинаковые пункты **не удаляем**: они относятся к разным этапам (ПА, ППА1, ППА2), и ответ студенту зависит
от этапа. Вместо удаления к тексту для поиска добавляем название раздела и подраздела — тогда поиск отличает
«ведомость при ППА1» от «ведомости при ППА2». Точных дублей (сходство 1,0) с одинаковым контекстом нет.

### Сокращения

В положении 12 сокращений (ПА, ППА1, КМ, ПТК, БаРС…), а студенты пишут «пересдача», «комиссия», «баллы».
Для поиска создаётся отдельное поле `text_search`: сокращения раскрыты, добавлен контекст раздела.
Исходный текст `text` не меняется — именно его ассистент цитирует.
""")

code("""
ABBR = {"ППА1": "первая повторная промежуточная аттестация (первая пересдача)",
        "ППА2": "вторая повторная промежуточная аттестация (вторая пересдача, комиссия)",
        "ППА": "повторная промежуточная аттестация (пересдача)",
        "ПА": "промежуточная аттестация (сессия, экзамен, зачёт)",
        "ПТК": "повторный текущий контроль", "ТК": "текущий контроль",
        "ККТ": "ключевая контрольная точка", "КТ": "контрольная точка", "КМ": "контрольный минимум",
        "БаРС": "балльно-рейтинговая система", "ИСУ": "информационная система университета",
        "РПД": "рабочая программа дисциплины", "КП": "курсовой проект", "КР": "курсовая работа"}
ABBR_RE = re.compile(r"\\b(" + "|".join(sorted(ABBR, key=len, reverse=True)) + r")\\b")

def expand(t):
    return ABBR_RE.sub(lambda m: f"{m.group(1)} ({ABBR[m.group(1)]})", t)

kb["n_abbr"] = kb.text.str.count(ABBR_RE.pattern)
kb["text_search"] = (kb.section.fillna("") + ". " + kb.subsection.fillna("") + ". " + kb.text.map(expand)).str.replace(r"\\.\\s*\\.", ".", regex=True)
print("Фрагментов с сокращениями:", (kb.n_abbr > 0).sum(), "из", len(kb))
kb.loc[kb.id == "itmo-7.8", ["text", "text_search"]].T
""")

md("""
### Длина фрагментов в токенах

Длина влияет на стоимость: в промпт Консультанта подставляются 5 найденных фрагментов. Токены считаются
токенизатором GigaChat через API (функция `tokens_count`); если ключ не задан, используется оценка
«символы / 4,5».
""")

code("""
import os
def count_tokens(texts, model="GigaChat-3-Pro"):
    if not os.environ.get("GIGACHAT_CREDENTIALS"):
        return [round(len(t) / 4.5) for t in texts], "оценка (символы / 4,5)"
    from gigachat import GigaChat
    with GigaChat(model=model, verify_ssl_certs=True, timeout=120) as g:
        res = []
        for i in range(0, len(texts), 50):
            res += [x.tokens for x in g.tokens_count(texts[i:i + 50], model=model)]
    return res, "токенизатор GigaChat-3-Pro"

kb["n_tokens"], TOK_SRC = count_tokens(kb.text.tolist())
kb["n_chars"] = kb.text.str.len()
print("Источник подсчёта:", TOK_SRC)
print("Символов на токен:", round(kb.n_chars.sum() / kb.n_tokens.sum(), 2))
kb.n_tokens.describe().round(1).to_frame("токенов во фрагменте").T
""")

code("""
q1, q3 = kb.n_tokens.quantile([0.25, 0.75]); upper = q3 + 1.5 * (q3 - q1)
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.hist(kb.n_tokens, bins=30, color=C_MAIN)
ax.axvline(200, color=C_ACC, ls="--"); ax.text(203, ax.get_ylim()[1] * 0.85, "допущение ЛР7: 200", color=C_ACC)
ax.axvline(upper, color=C_GRAY, ls=":"); ax.text(upper + 3, ax.get_ylim()[1] * 0.4, f"граница выбросов {upper:.0f}", color=C_GRAY)
ax.set_xlabel("токенов во фрагменте"); ax.set_ylabel("фрагментов")
ax.set_title("Длина фрагментов базы знаний")
plt.tight_layout(); plt.savefig(FIG / "kb_tokens.png", dpi=200); plt.show()
print("Длиннее границы выбросов:", kb.loc[kb.n_tokens > upper, ["id", "n_tokens"]].values.tolist())
""")

md("""
Длинные фрагменты — это пункты-перечни (ответственность сторон, состав комиссии), а не ошибки извлечения.
Их **не режем**: разрезанный перечень теряет смысл, а 5 таких фрагментов всё равно помещаются в контекст
модели. Учитываем их в экономике: среднюю длину фрагмента берём из этой таблицы, а не из допущения.

## A.4. Преобразования и сохранение

- `section_code` — Label Encoding раздела документа (8 разделов положения + закон): нужен для фильтра поиска
  и для анализа, из каких разделов приходят ответы;
- масштабирование не применяется: числовые признаки (длина) не подаются в модель, они нужны только для расчёта
  стоимости.
""")

code("""
from sklearn.preprocessing import LabelEncoder
le_sec = LabelEncoder()
kb["section_code"] = le_sec.fit_transform(kb.section)
kb_out = kb[["id", "doc", "section", "section_code", "subsection", "point", "text", "text_search", "n_chars", "n_tokens"]]
kb_out.to_csv(PREP / "kb_fragments.csv", index=False, encoding="utf-8")
display(pd.DataFrame({"section": le_sec.classes_, "section_code": range(len(le_sec.classes_))}))
""")

code("""
raw_mean_tokens = round(pages.n_chars[pages.n_chars > 0].mean() / (kb.n_chars.sum() / kb.n_tokens.sum()))
compare_kb = pd.DataFrame({
    "Сырые данные (PDF по страницам)": [len(pages), "страница", "есть, 44 × 5 строк", "есть (26 стр.)", "57", raw_mean_tokens, "нет", "нет"],
    "Подготовленные (kb_fragments.csv)": [len(kb), "пункт / термин / часть статьи", "нет", "нет", "0",
                                          round(kb.n_tokens.mean()), "раздел, подраздел, пункт", "есть (text_search)"],
}, index=["записей", "единица записи", "колонтитулы", "приложения и листы согласования", "служебные символы",
          "средняя длина, токенов", "метаданные для ссылки", "раскрытые сокращения"])
compare_kb
""")

# ---------------------------------------------------------------- B
md("""
# Часть B. Журнал обращений к кураторам (синтетический)

## B.1. Загрузка и описание

Одна строка — одно сообщение студента куратору. Поля: `msg_id`, `user_id` (псевдоним), `created` (время),
`channel` (telegram / email / isu), `text`, `category` (категория, которую поставил куратор), `curator`,
`reply_delay_h` (через сколько часов пришёл ответ), `curator_minutes` (сколько минут куратор потратил на ответ).

Как получены данные: 425 формулировок по 33 сценариям сгенерированы GigaChat-3-Pro (`scripts/gen_paraphrases.py`),
журнал за 2025/26 учебный год собран скриптом `scripts/build_raw_log.py`: число студентов, сезонность,
частоты сценариев, время ответа и доли дефектов заданы в нём явно.
""")

code("""
raw = pd.read_csv(RAW / "curator_requests_raw.csv", dtype={"created": str})
print(raw.shape)
raw.info()
raw.head(5)
""")

md("## B.2. Анализ проблем качества")

code("""
problems = {}
problems["полные дубли строк"] = int(raw.duplicated().sum())
problems["повтор msg_id"] = int(raw.msg_id.duplicated().sum())
txt = raw.text.fillna("").str.strip()
problems["пустые / стикер / фото"] = int(txt.isin(["", "[стикер]", "[фото]"]).sum())
PII = {"email": r"[\\w.]+@[\\w.]+", "телефон": r"\\+7[\\s\\d()-]{10,}", "номер ИСУ": r"ИСУ \\d{6}",
       "ФИО": r"Это [А-ЯЁ][а-яё]+ [А-ЯЁ][а-яё]+"}
for k, r in PII.items():
    problems[f"личные данные: {k}"] = int(txt.str.contains(r, regex=True).sum())
fmt = raw.created.str.match(r"^\\d{4}-").map({True: "ГГГГ-ММ-ДД", False: None})
fmt = fmt.fillna(raw.created.str.match(r"^\\d{2}\\.").map({True: "ДД.ММ.ГГГГ", False: None})).fillna("unix-время")
problems["форматов даты"] = fmt.nunique()
problems["вариантов написания категории"] = raw.category.nunique()
problems["нет категории"] = int(raw.category.isna().sum())
problems["время куратора 0 или 999 мин"] = int(raw.curator_minutes.isin([0, 999]).sum())
problems["текст длиннее 1000 символов"] = int((txt.str.len() > 1000).sum())
problems["артефакты генерации «[...]» в тексте"] = int(txt.str.contains(r"\\[[^\\]]*[а-яё][^\\]]*\\]", regex=True).sum() - txt.isin(["[стикер]", "[фото]"]).sum())
pd.Series(problems, name="строк").to_frame()
""")

code("""
display(fmt.value_counts().to_frame("строк"))
display(raw.category.value_counts(dropna=False).to_frame("строк"))
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
axes[0].hist(raw.curator_minutes, bins=50, color=C_MAIN); axes[0].set_title("Время куратора, мин (сырые)")
axes[0].set_xlabel("минут"); axes[0].set_ylabel("сообщений")
axes[1].hist(txt.str.len(), bins=50, color=C_MAIN); axes[1].set_title("Длина сообщения, символов (сырые)")
axes[1].set_xlabel("символов")
plt.tight_layout(); plt.savefig(FIG / "log_raw_outliers.png", dpi=200); plt.show()
""")

md("""
**Что не так с сырым журналом:**

- **дубли** двух видов: одна запись выгружена дважды (полный дубль) и студент отправил то же сообщение повторно
  через минуту (новый `msg_id`, тот же текст) — второй вид не ловится `duplicated()`;
- **пустые сообщения** (стикеры, фото) — в них нет вопроса;
- **личные данные** в тексте: почта, телефон, ФИО, номер ИСУ — их нельзя передавать во внешнюю модель и хранить
  в тестовом наборе;
- **три формата даты** в одном столбце (по каналам), из-за чего `created` прочитан как строка;
- **категория** записана 18 способами («правила», «Правила», «правила␣», «rules»…) и не заполнена у части строк;
- **ошибки ввода времени куратора**: 0 и 999 минут;
- **выбросы по длине**: сообщения с пересланным текстом закона;
- **артефакты генерации**: квадратные скобки вокруг слов («[Добрый день]») — особенность ответа модели, в
  реальном журнале их не было бы.
""")

md("## B.3. Очистка")

code("""
log = raw.copy()
steps = [("исходно", len(log))]

# 1. Полные дубли выгрузки
log = log.drop_duplicates(); steps.append(("удалены полные дубли", len(log)))

# 2. Даты: три формата -> datetime
def parse_dt(s):
    if re.fullmatch(r"\\d{9,10}", s):
        return pd.to_datetime(int(s), unit="s")
    if re.match(r"\\d{2}\\.", s):
        return pd.to_datetime(s, format="%d.%m.%Y %H:%M")
    return pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S")
log["created"] = log.created.map(parse_dt)

# 3. Повторная отправка: тот же студент и текст в пределах 5 минут
log = log.sort_values(["user_id", "text", "created"])
gap = log.groupby(["user_id", "text"]).created.diff()
RESENT = int((gap.notna() & (gap <= pd.Timedelta(minutes=5))).sum())
log = log[~(gap.notna() & (gap <= pd.Timedelta(minutes=5)))]; steps.append(("удалены повторные отправки", len(log)))

# 4. Пустые сообщения
log["text"] = log.text.fillna("").str.strip()
log = log[~log.text.isin(["", "[стикер]", "[фото]"])]; steps.append(("удалены пустые / стикеры / фото", len(log)))
pd.DataFrame(steps, columns=["шаг", "строк"])
""")

code("""
# 5. Артефакты генерации: «[Добрый день]» -> «Добрый день»
log["text"] = log.text.str.replace(r"\\[([^\\]]*)\\]", r"\\1", regex=True)

# 6. Пересланный текст: оставляем вопрос, цитату отрезаем
log["had_quote"] = log.text.str.contains("Вот что я нашёл:")
log["text"] = log.text.str.split("Вот что я нашёл:").str[0].str.strip()

# 7. Маскирование личных данных (после шага 5, чтобы скобки маски не удалились)
MASKS = [(PII["email"], "[EMAIL]"), (PII["телефон"], "[PHONE]"), (r"ИСУ \\d{6}", "ИСУ [ID]"),
         (r"Это [А-ЯЁ][а-яё]+ [А-ЯЁ][а-яё]+", "Это [NAME]")]
pii_before = sum(log.text.str.contains(r, regex=True).sum() for r, _ in MASKS)
for r, m in MASKS:
    log["text"] = log.text.str.replace(r, m, regex=True)
print("Замаскировано вхождений личных данных:", pii_before)
print("Осталось:", sum(log.text.str.contains(r, regex=True).sum() for r, _ in MASKS[:2]))
""")

code("""
# 8. Категория: приведение 18 вариантов к 5 значениям словарём, пропуски -> «не размечено»
CAT_MAP = {"правила": "правила", "rules": "правила", "уточнение": "уточнение", "нужна группа": "уточнение",
           "личный": "личный", "personal": "личный", "личное": "личный", "нет в базе": "нет в базе",
           "другое": "нет в базе", "вне темы": "вне темы", "оффтоп": "вне темы"}
had_label = log.category.notna()
log["category"] = log.category.str.strip().str.lower().map(CAT_MAP)
print("Не распознано словарём:", int((had_label & log.category.isna()).sum()))
log["category"] = log.category.fillna("не размечено")

# 9. Время куратора: 0 и 999 — ошибки ввода -> медиана по категории
bad = log.curator_minutes.isin([0, 999])
med = log[~bad].groupby("category").curator_minutes.median()
log.loc[bad, "curator_minutes"] = log.loc[bad, "category"].map(med)
print("Исправлено значений времени:", bad.sum())

# 10. Кодирование категориальных признаков (Label Encoding)
le_cat, le_ch = LabelEncoder(), LabelEncoder()
log["category_code"] = le_cat.fit_transform(log.category)
log["channel_code"] = le_ch.fit_transform(log.channel)
log["month"] = log.created.dt.to_period("M").astype(str)
log["n_chars"] = log.text.str.len()
log["n_tokens"], _ = count_tokens(log.text.tolist())
log = log.sort_values("created").reset_index(drop=True)
display(pd.DataFrame({"category": le_cat.classes_, "code": range(len(le_cat.classes_))}).T)
""")

code("""
log.to_csv(PREP / "curator_requests_clean.csv", index=False, encoding="utf-8")
compare_log = pd.DataFrame({
    "Сырые": [len(raw), int(raw.duplicated().sum()) + RESENT, "строка, 3 формата", raw.category.nunique(dropna=True),
              int(raw.category.isna().sum()), int(raw.curator_minutes.isin([0, 999]).sum()),
              sum(txt.str.contains(r, regex=True).sum() for r in PII.values()), "нет"],
    "Подготовленные": [len(log), 0, "datetime",
                       log.category.nunique(), int((log.category == "не размечено").sum()), 0,
                       sum(log.text.str.contains(r, regex=True).sum() for r, _ in MASKS[:2]), "category_code, channel_code"],
}, index=["строк", "дубли (полные и повторные отправки)", "время", "значений категории", "без категории", "ошибки времени куратора",
          "сообщений с личными данными", "закодированные признаки"])
compare_log
""")

md("## B.4. Анализ подготовленного журнала")

code("""
by_month = log.groupby("month").agg(msgs=("msg_id", "size"), hours=("curator_minutes", lambda s: s.sum() / 60))
fig, ax = plt.subplots(figsize=(8, 3))
ax.bar(by_month.index, by_month.msgs, color=[C_ACC if m[-2:] in ("01", "02", "06") else C_MAIN for m in by_month.index])
for x, (m, h) in enumerate(zip(by_month.msgs, by_month.hours)):
    ax.text(x, m + 2, f"{h:.0f} ч", ha="center", fontsize=8, color="#444")
ax.set_ylabel("обращений"); ax.set_title("Обращения к кураторам по месяцам\\nподпись — часы работы кураторов; оранжевым — сессия и пересдачи", fontsize=9)
plt.xticks(rotation=45); plt.tight_layout(); plt.savefig(FIG / "log_months.png", dpi=200); plt.show()
""")

code("""
cat = log.groupby("category").agg(обращений=("msg_id", "size"), минут_в_среднем=("curator_minutes", "mean"),
                                  часов_всего=("curator_minutes", lambda s: s.sum() / 60),
                                  задержка_ответа_ч=("reply_delay_h", "median")).round(1)
cat["доля, %"] = (cat.обращений / cat.обращений.sum() * 100).round(1)
cat.sort_values("обращений", ascending=False)
""")

code("""
session = log.created.dt.month.isin([1, 2, 6])
delay = pd.DataFrame({"медиана, ч": [log.reply_delay_h[session].median(), log.reply_delay_h[~session].median()],
                      "90-й перцентиль, ч": [log.reply_delay_h[session].quantile(.9), log.reply_delay_h[~session].quantile(.9)]},
                     index=["сессия и пересдачи (янв, фев, июн)", "остальные месяцы"]).round(1)
delay
""")

code("""
fig, ax = plt.subplots(figsize=(8, 2.6))
ax.hist(log.n_tokens, bins=30, color=C_MAIN)
ax.set_xlabel("токенов"); ax.set_ylabel("сообщений"); ax.set_title("Длина вопроса после очистки")
plt.tight_layout(); plt.savefig(FIG / "log_len.png", dpi=200); plt.show()
log.n_tokens.describe().round(1).to_frame("токенов в вопросе").T
""")

md("""
## B.5. Тестовый набор для агента

Тестовый набор — 60 сообщений из подготовленного журнала, стратифицированных по сценариям: по одному примеру каждого из 33 сценариев,
остальные 27 — случайно из журнала (размер набора — 60, как планировалось в ЛР6). Одинаковые формулировки
встречаются в журнале несколько раз (разные студенты пишут похоже), поэтому в набор каждая формулировка попадает
один раз, а в выборки для настройки агента — только формулировки, которых нет в тестовом наборе. Ожидаемое действие и пункты документа известны из сценария генерации (`data/synthetic/log_truth.csv`).
В реальном проекте их размечает аналитик по документу, а проверяет куратор.
""")

code("""
import sys
sys.path.insert(0, "scripts")
from intents import INTENTS
truth = pd.read_csv("data/synthetic/log_truth.csv")
meta = pd.DataFrame(INTENTS)[["id", "cat", "action", "points"]].rename(columns={"id": "intent"})
lab = log.merge(truth, on="msg_id").merge(meta, on="intent")
lab = lab[lab.category != "не размечено"].drop_duplicates("text")   # одна формулировка — один раз
test = lab.groupby("intent").sample(1, random_state=7)              # минимум 1 пример каждого сценария
extra = lab[~lab.text.isin(test.text)].sample(60 - len(test), random_state=7)
test = pd.concat([test, extra]).sort_values("intent")
test["points"] = test.points.map(lambda p: ";".join(p))
assert test.intent.notna().all() and test.text.is_unique
test[["msg_id", "intent", "text", "action", "points"]].to_csv(PREP / "test_set.csv", index=False, encoding="utf-8")
print("Тестовый набор:", len(test), "| по действиям:", test.action.value_counts().to_dict())
""")

md("""
## B.6. Выводы по данным

**Набор A (реальный).** После очистки база знаний — это пункты положения, термины и части ст. 58, у каждого
есть номер для ссылки. Средняя длина фрагмента меньше, чем закладывалось в ЛР7 (200 токенов), поэтому расчёт
стоимости в этапе 6 сделан по измеренной длине. Данных достаточно для первой темы (сессия и пересдачи); для
других тем (академический отпуск, стипендии, общежитие) документы ещё не собраны — именно эти вопросы в
журнале попадают в категорию «нет в базе».

**Набор B (синтетический).** Закономерности журнала — сезонность, доля вопросов по правилам, время кураторов —
заданы параметрами генерации, поэтому анализ **не доказывает** их, а показывает, как будет анализироваться реальный
журнал и какие решения из него следуют. Что в наборе соответствует реальности: формулировки (их писала модель как
первокурсник, со сленгом и опечатками), структура полей и виды дефектов выгрузки. Что нет: частоты, время
ответа, доли дефектов. Для пилота нужен реальный обезличенный журнал за семестр — минимум несколько сотен
обращений, — по нему пересчитываются доля автоматизируемых вопросов и экономия времени кураторов.
""")

# ---------------------------------------------------------------- save
if __name__ == "__main__":
    nb = nbf.v4.new_notebook(cells=C, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                "language_info": {"name": "python"}})
    out = Path(__file__).parents[1] / "01_data.ipynb"
    nbf.write(nb, out)
    print("written", out, len(C), "cells")
