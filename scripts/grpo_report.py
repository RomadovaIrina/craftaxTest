"""Russian GRPO chapter for the local review HTML. All charts use local measurements."""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

import grpo_report_data as d

sys.path.insert(0, str(d.ROOT / "src"))
from clat.metrics import paired_comparison

HERE = Path(__file__).parent
LABEL = {"sft": "До RL", "legacy": "GRPO · исходная награда",
         "regular_s0": "0/1 · 3e−6 · сид 0", "slow_s0": "0/1 · 1e−6 · сид 0",
         "slow_s1": "0/1 · 1e−6 · сид 1"}
SPLIT = {"confirm": "Новые", "final": "Исходные"}
COLORS = ["#657388", "#b65116", "#155abc", "#007f68"]


def chart(logs, key, title, image):
    fig, ax = plt.subplots(figsize=(6.3, 3.25))
    for i, name in enumerate(d.TRAIN):
        log = logs[name]
        if key in ("sr", "iron"):
            points = [(row["env_steps"], row["dev"]["goal_sr"] if key == "sr" else
                       5 * row["dev"]["by_goal"]["collect_iron"]["goal_sr"]) for row in log if "dev" in row]
        else:
            points = [(row["env_steps"], row[key]) for row in log if row.get(key) is not None]
        ax.plot([s/1000 for s, _ in points], [val for _, val in points],
                color=COLORS[i], marker=("s","^","o","D")[i] if key in ("sr", "iron") else None,
                markersize=4.5, linewidth=1.9 if i>1 else 1.5, linestyle=("--",":","-","-.")[i])
    if key == "sr":
        ax.set_ylim(.48, .85)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if key == "iron":
        ax.set(ylim=(-.25, 5.25), yticks=range(6))
    if key == "approx_kl":
        ax.set_ylim(bottom=0)
    ax.set(xlim=(-1, 62), xlabel="Шаги среды, тыс.", ylabel=title)
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    return image(fig, title)


def paired_results(data, tab):
    rows = []
    for split in d.SPLITS:
        arms = data[split]
        ref = arms["sft"]
        for label in d.PRIMARY[1:]:
            other = arms[label]
            pair = paired_comparison({k:v["won"] for k,v in ref.items()},
                                     {k:v["won"] for k,v in other.items()})
            wins, losses, common = d.paired(ref, other)
            delta = st.median(other[k]["steps"]-ref[k]["steps"] for k in common)
            rows.append((SPLIT[split], label[-1], len(wins), len(losses), len(common),
                         f'{len(wins)-len(losses):+d}', f'{pair["ci_low"]*100:+.0f} … {pair["ci_high"]*100:+.0f}',
                         f'{pair["mcnemar_p"]:.3f}', f'{delta:+g}'))
    return tab(["Карты","Сид","Выиграно","Потеряно","Решили обе","Δ SR, п.п.","95% ДИ, п.п.","p","Δ шагов"], rows)


def totals(rows):
    return sum(e["won"] for e in rows.values())


def goal_table(data, goals, tab):
    rows = []
    for g, label in goals.items():
        cols = []
        for split in d.SPLITS:
            for arm in d.PRIMARY:
                cols.append(sum(e["won"] for e in data[split][arm].values() if e["goal"] == g))
        rows.append((label, *cols))
    rows.append(("Всего из 100", *(totals(data[s][arm]) for s in d.SPLITS for arm in d.PRIMARY)))
    return tab(["Цель · из 20","Новые · SFT","Сид 0","Сид 1","Исходные · SFT","Сид 0","Сид 1"], rows)


def stage_table(data, goal, tab):
    stages = ["MAKE_WOOD_PICKAXE", "COLLECT_STONE", "MAKE_STONE_PICKAXE"]
    headings = ["Карты", "Политика", "Деревянная кирка", "Камень", "Каменная кирка"]
    if goal == "collect_iron":
        stages += ["IRON", "adjacent", "COLLECT_IRON"]
        headings += ["Видна руда", "Рядом", "Добыли"]
    rows = []
    for split in d.SPLITS:
        for label in d.PRIMARY:
            eps = data[split][label]
            rows.append((SPLIT[split], "SFT" if label == "sft" else f"Сид {label[-1]}",
                         *(d.reached(eps, goal, stage) for stage in stages)))
    return tab(headings, rows)


def checkpoint_table(data, tab):
    def value(rows):
        iron = sum(e["won"] for e in rows.values() if e["goal"] == "collect_iron")
        return f"{totals(rows)} · {iron}"
    rows = []
    for arm in ("sft", *d.TRAIN):
        tune = data["tune"].get(arm.split("_")[0]) if arm.endswith("s0") else None
        confirm = data["confirm"].get(arm)
        best = data["final"].get(arm+"_best")
        rows.append((LABEL[arm],value(tune) if tune else "—",value(data["final"][arm]),
                     value(best) if best else "—",value(confirm) if confirm else "—"))
    return tab(["Политика","Подбор · last","Исходные · last","Исходные · best","Новые · last"],rows)


def training_table(logs, tab):
    rows = []
    for name in d.TRAIN:
        log = logs[name]
        live = sum(row.get("group_count",0)-row.get("tied_groups",0) for row in log)
        groups = sum(row.get("group_count",0) for row in log)
        dev = [r for r in log if "dev" in r]
        best = max(dev,key=lambda r:(r["dev"]["goal_sr"], r["dev"]["return_env"]))
        def result(r):
            return f'{round(r["dev"]["goal_sr"]*25)}/25 · ит. {r["iteration"]}'
        rows.append((LABEL[name], f'{log[-1]["env_steps"]:,}'.replace(",", " "), f"{live}/{groups}",
                     result(best), result(dev[-1]), f'{st.median(r["approx_kl"] for r in log if r.get("approx_kl") is not None):.4f}'))
    return tab(["Политика", "Шаги среды", "Группы с сигналом", "Лучший dev", "Последний dev", "Медиана KL"],rows)


def chapter(goals, tab, details, image):
    data = d.load_evals()
    d.add_replay(data, json.loads(d.CACHE.read_bytes()))
    logs = {name:d.training(name) for name in d.TRAIN}
    # This is an analysis of a frozen run. Fail on stale narrative if artifacts change.
    for split, expected in {"confirm": (78, 83, 78, 73), "final": (78, 72, 77, 75),
                            "tune": (81, 86)}.items():
        if tuple(totals(arm) for arm in data[split].values())[:len(expected)] != expected:
            raise ValueError(f"Revisit GRPO commentary for {split}")
    body = """
    <p class="g-lead">GPT-2 после GRPO чаще делал каменную кирку на обоих наборах карт при обоих сидах.
    На новых картах один запуск дал <strong>+5 п.п.</strong> к общему успеху, другой повторил результат до RL.
    На исходных картах обе версии уступили GPT-2 до обучения с подкреплением.</p>
    <div class="g-summary">
      <div><h3>Новые карты · проверка</h3><b>78 → 83 <span>и</span> 78</b>
      <p>Сид 0 выиграл 10 карт и потерял 5. Сид 1 выиграл 10 и потерял 10.</p></div>
      <div><h3>Исходные карты · сравнение</h3><b>78 → 72 <span>и</span> 77</b>
      <p>Сид 0 выиграл 6 карт и потерял 12. Сид 1 выиграл 10 и потерял 11.</p></div>
    </div>
    <p>Сравниваем последние веса после GRPO с тем же GPT-2 после SFT на данных GPT-OSS.
    Для каждой карты совпадают цель и сиды карты, среды и генерации. Сиды 0 и 1 меняют выбор ответов
    при обучении и порядок мини-батчей. Каждый результат на карте получен за одну попытку.</p>
    <p>Скорость обучения выбрали на <strong>отдельных 100 картах</strong>. Там 1e−6 дал 86 побед,
    а 3e−6 — 81. Оба варианта добыли железо 12 раз из 20. Эти 86% относятся только к подбору.
    Исходные карты уже использовались в диагностике. Новые 100 карт отложили до выбора настройки.</p>
    """
    body += details("Все варианты, включая исходный GRPO и лучшие чекпойнты",
        "<p>В ячейке первое число — победы из 100, второе — добыча железа из 20. Прочерк означает, что такой оценки в серии нет. "
        "Last — последние веса, best — веса с лучшим SR на 25 dev-картах. При равенстве SR учитывали игровую отдачу.</p>"
        +checkpoint_table(data, tab)+"<p>Для варианта 3e−6 на новых картах отдельной оценки нет. "
        "На исходных картах он набрал 77 против 72 у выбранного 1e−6 при сиде 0. Преимущество меньшего шага обучения зависит от выборки.</p>")
    body += details("Сколько карт изменили исход и насколько точны оценки",paired_results(data, tab)+
        "<p>Выиграно — после GRPO достигнута ранее проваленная цель. Потеряно — обратный переход. "
        "Доверительный интервал рассчитан парным бутстрэпом по картам, 10 000 повторов. "
        "Значение p получено двусторонним точным тестом Мак-Немара. Все интервалы включают ноль. "
        "Δ шагов — медиана разностей после и до обучения на совместно решённых картах. "
        "Раннюю смерть нельзя считать ускорением. Повторы на одних картах зависимы.</p>")
    body += '<h3>Что изменилось по целям</h3>'+goal_table(data,goals,tab)
    body += """
    <p><strong>Почему прибавка на новых картах составила пять побед только у первого сида.</strong>
    У сида 0 каменная кирка дала +5, железо +1, деревянная кирка −1. У сида 1 три дополнительные каменные
    кирки компенсируются тремя потерянными деревянными. На исходных картах главный вклад в просадку
    дало железо, по −4 и −3 победы. При 20 картах на цель одна победа меняет SR на 5 п.п.</p>
    <h3>Как менялось обучение</h3>
    <p>Сравниваем четыре запуска от одних весов. На графиках показаны фактические шаги среды.
    Каждая точка — проверка на одних и тех же 25 dev-картах, пять на каждую цель.</p>
    """
    legend = '<div class="g-legend">'+''.join(f'<span style="--arm:{color}">{mark} {LABEL[name]}</span>'
                for name,color,mark in zip(d.TRAIN,COLORS,"■▲●◆"))+'</div>'
    def charts(items):
        return legend+'<div class="g-plots">'+''.join('<div>'+chart(logs,key,title,image)+'</div>'
                                                      for key,title in items)+'</div>'
    body += charts([("sr","Успех на dev, %"),("iron","Железо, побед из 5")])
    body += """<p>При 1e−6 оба сида достигали 20/25. У сида 0 уже на следующей проверке осталось 14/25.
    Пять эпизодов с железом дают шаг в 20 п.п. Даже высокий пик на dev слабо предсказывает итог.
    Оценка выполнялась раз в пять итераций, поэтому кривая может заканчиваться до 60 тысяч шагов.</p>"""
    body += details("Награда, частота обновлений, энтропия и KL",
        """<p>Вместо критика GRPO сравнивает четыре попытки на одной обучающей карте.
        В исходном варианте сравнивали сумму наград Craftax с бонусом за цель. В восьми группах по железу
        провалились все четыре попытки. В 16 из этих 32 эпизодов суммарный балл оказался выше среднего
        в группе, и все действия попытки получили положительное преимущество.</p>
        <p>В новом варианте за достижение цели ставим 1, за провал 0. Одинаковый исход четырёх попыток
        даёт нулевое преимущество. При разных исходах все решения одной попытки получают общий сигнал,
        с весом шага, обратно пропорциональным длине партии. Такой сигнал не показывает, какой поворот был полезен.
        Для сида 0 при 1e−6 различия в успехе были лишь в 57 из 145 групп.</p>"""
        +training_table(logs,tab)+charts([("action_entropy","Энтропия частот действий, нат"),("approx_kl","Средняя оценка KL")])+
        """<p>Энтропия рассчитана по частотам исполненных действий в каждой партии из 20 эпизодов.
        KL описывает величину обновления относительно политики, собравшей партию. Меньший LR дал меньшую
        медиану KL. Это само по себе не гарантирует прирост SR. Вариант 3e−6 позволяет сравнить две
        схемы награды при одинаковом LR. Модель с 1e−6 меняет сразу два параметра относительно исходного GRPO.</p>
        <p>Сравнение с PPO остаётся описательным. На 20 эпизодов GRPO видел пять уникальных карт.
        В PPO каждая попытка получала свою карту. В этой серии GRPO проверяли только на GPT-2.</p>
        <p><a href="docs/grpo_craftax.md">Протокол и источник алгоритма</a> ·
        <a href="src/clat/grpo.py">Расчёт преимущества</a> ·
        <a href="runs/cleanrl_comparison/grpo_goal/receipts.sha256">Контрольные суммы результатов</a></p>""")
    return body, diagnosis(data, goals, tab, details)


def routes(arms, seed):
    key = next(k for k, row in arms["sft"].items() if row["seed"] == seed)
    runs = [arms[model][key] for model in d.PRIMARY]
    points = [p for row in runs for p in row["path"]]
    assert {p[2] for p in points} == {0}
    r, c, _ = zip(*points)
    scale = min(268/(max(c)-min(c)), 160/(max(r)-min(r)))
    def xy(p):
        return (160+(p[1]-(min(c)+max(c))/2)*scale, 105+(p[0]-(min(r)+max(r))/2)*scale)
    def path(seq):
        return " ".join("%.1f,%.1f"%xy(p) for p in seq)
    charts = []
    for model, row, color in zip(("SFT", "GRPO · сид 0", "GRPO · сид 1"),runs,(COLORS[0],*COLORS[2:])):
        route = row["path"]
        pick = row["unlock"]["MAKE_STONE_PICKAXE"]
        start_x, start_y = xy(route[0])
        px, py = xy(route[pick-1])
        ex, ey = xy(route[-1])
        end = (f'<circle r="5" cx="{ex}" cy="{ey}" fill="#007f68" stroke="white" stroke-width="1.5"/>'
               if row["won"] else f'<path d="M{ex-5},{ey-5}l10,10m-10,0l10,-10" stroke="#b13832" stroke-width="3"/>')
        ore = row["seen"]["IRON"] or "—"
        result = "Добыча" if row["won"] else "Гибель"
        charts.append(f"""<div><b style="color:{color}">{model}</b>
        <svg viewBox="0 0 320 210" role="img" aria-label="Маршрут {model}, {row['steps']} шагов">
        <defs><pattern id="grid-{seed}-{len(charts)}" width="{scale}" height="{scale}" patternUnits="userSpaceOnUse" x="{start_x}" y="{start_y}">
        <path d="M0,{scale}V0H{scale}" fill="none" stroke="#d8e2ef" stroke-width="1"/></pattern></defs>
        <rect width="320" height="210" fill="url(#grid-{seed}-{len(charts)})"/>
        <polyline points="{path(route[:pick])}" fill="none" stroke="{color}" stroke-width="2.5" opacity=".58" stroke-dasharray="4 2"/>
        <polyline points="{path(route[pick-1:])}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round"/>
        <circle cx="{start_x}" cy="{start_y}" r="4" fill="white" stroke="#15283e" stroke-width="2"/>
        <path d="M{px},{py-6}l6,6 -6,6 -6,-6Z" fill="#edaa27" stroke="#644606"/>{end}
        </svg><div>Кирка · {pick} &nbsp; Руда видна · {ore}</div><strong>{result} · шаг {row['steps']}</strong></div>""")
    return '<div class="g-routes">'+''.join(charts)+'</div>'


def diagnosis(data, goals, tab, details):
    items = {s:d.map_rows(data[s]) for s in d.SPLITS}
    cases = {}
    for split in d.SPLITS:
        arms = data[split]
        a, b = [d.paired(arms["sft"],arms[l]) for l in d.PRIMARY[1:]]
        cases[split] = [set(a[j]) & set(b[j]) for j in (0,1)]
    lost = [k for k in cases["final"][1] if data["final"]["sft"][k]["goal"] == "collect_iron"]
    def outcomes(label):
        rows = [data["final"][label][k] for k in lost]
        return (len(rows),sum("MAKE_STONE_PICKAXE" in x["unlock"] for x in rows),
                sum(x["seen"]["IRON"] is not None for x in rows))
    assert [outcomes(l) for l in d.PRIMARY] == [(5,5,5),(5,4,0),(5,4,1)]
    body = """
    <p class="g-lead">У исходного GPT-2 на обоих наборах было по 78 побед. Но на исходных картах он
    чаще добывал железо (12 против 9), а на новых чаще добывал камень (19 против 16).
    Равный общий SR скрывает разные места, где прерывается цепочка действий.</p>
    <h3>Где появился выигрыш по каменной кирке</h3>
    <p>На новых картах с задачей сделать каменную кирку исходная модель добыла камень в 13 партиях.
    У сида 0 таких партий стало 19. Из шести новых побед пять пришлись на карты, где SFT не успел
    добыть камень. На исходных картах тот же сид добыл камень ровно столько же раз, сколько SFT,
    и итоговый счёт вырос лишь с 11 до 12.</p>
    """
    body += stage_table(data, "make_stone_pickaxe", tab)
    body += """
    <h3>Где потерялось железо</h3>
    <p>Здесь цель — добыть железо. Каменная кирка стала промежуточным этапом. В каждой строке 20 других карт.
    Руду считаем видимой, когда освещённая клетка железа попала в обзор 9×11 уже после изготовления кирки.
    «Рядом» означает соседнюю клетку по горизонтали или вертикали.</p>
    """
    body += stage_table(data, "collect_iron", tab)
    body += """
    <p><strong>На исходных картах оба сида потеряли одни и те же пять побед по железу.</strong>
    В четырёх случаях обе версии сделали каменную кирку. После крафта сид 0 ни разу не увидел руды
    на этих четырёх картах, сид 1 увидел её один раз и не подошёл вплотную. На пятой карте оба остановились
    ещё до деревянной кирки. В двух наборах во всех 57 эпизодах, где агент с каменной киркой
    добрался до соседней клетки с железом, он добыл его.</p>
    <p>На новых картах оба сида улучшили результат на одних и тех же семи картах — четыре с киркой
    и три с железом. Две победы по железу оба потеряли. Даже у сида 1, который увидел руду
    в 14 эпизодах из 20, пять таких эпизодов закончились до подхода к ней.</p>
    <h3>Два маршрута с противоположными исходами</h3>
    <p>В каждой тройке одинаковые карта и масштаб. Север сверху. Кружок с белой серединой — позиция после
    первого хода, пунктир — путь до каменной кирки, жёлтый ромб — крафт, сплошная линия — дальнейший путь.
    Зелёная точка отмечает добычу, красный крест — гибель. Повторные посещения накладываются.
    Координаты взяты из журнала оценивания. Модель их не получала.</p>
    <div class="g-case"><h4>Новая карта 30238962 · обе версии нашли руду</h4>
    <p>На шестом шаге исходная модель пошла вправо, а модель с сидом 0 — влево.
    Оба сида GRPO добыли камень на шаге 19 и увидели железо сразу после крафта.
    SFT сделал кирку на шаге 59, но за оставшиеся 263 шага руда в обзор не попала.</p>
    """
    body += routes(data["confirm"], 30238962)
    body += """</div><div class="g-case"><h4>Исходная карта 30110952 · ранняя кирка не спасла</h4>
    <p>На втором шаге SFT выбрал движение вправо, обе версии GRPO — влево.
    Они сделали кирку на 37 и 48 шагов раньше, но после крафта не увидели руду.
    SFT увидел её на шаге 119 и добыл на шаге 126.</p>"""
    body += routes(data["final"], 30110952)
    body += """</div><h3>Что объясняют эти наблюдения</h3>
    <p>На этих картах различия можно проследить до поиска ресурсов и выхода к руде.
    Агент видит только текущий обзор. В этой серии у него нет карты пройденных клеток.
    GRPO даёт одно преимущество всей попытке. Удачный крафт и последующее блуждание могут получить
    один и тот же знак. Это возможное объяснение слабого переноса навыка поиска.</p>
    <p>По одной траектории нельзя установить, что исход определил конкретный поворот или рельеф.
    Наборы отличаются и картами, и случайными событиями среды, и сидами генерации.
    <a href="#grpo-spatial">Память и активный поиск проверили на тех же картах с железом</a>.
    В каждом эпизоде использовали один сид генерации. Повтор с несколькими сидами помог бы
    отделить трудность карты от случайности выбранного маршрута.</p>
    <p class="g-note">Для двух сложных целей локально воспроизведены 240 траекторий по записанным действиям.
    На каждом шаге проверены новые достижения, изменение состояния и завершение эпизода.
    Итоговые достижения и исход совпали во всех 240 случаях.</p>
    <h3 id="grpo-maps">Сравнение по каждой карте</h3>
    <p>По вертикали — число шагов до конца эпизода. Круг означает успех, крест — провал.
    Соседние точки соединены для чтения. Порядок карт задан списком эпизодов и не отражает сложность.
    Нажмите на точку или выберите карту, чтобы увидеть шаг каждого достижения.</p>
    <div class="g-tool">
    <div class="g-controls"><label>Набор<select id="g-split"><option value="confirm">Новые 100</option>
    <option value="final">Исходные 100</option></select></label><label>Цель<select id="g-goal">"""
    body += "".join(f'<option value="{k}" {"selected" if k=="collect_iron" else ""}>{v}</option>'
                    for k,v in goals.items())
    body += """</select></label><label>Карта<select id="g-map"></select></label></div>
    <div id="g-keys" class="g-legend"></div>
    <div class="scroll"><svg id="g-steps" viewBox="0 0 960 302" role="img" aria-label="Число шагов на двадцати картах"></svg></div>
    <div id="g-events" aria-live="polite"></div>
    <p class="g-note">В таблице показаны номера шагов. Прочерк — событие не произошло до конца эпизода.
    «Без эффекта» — число действий, которые не изменили позицию, направление, инвентарь или карту.</p>
    <noscript>Для переключения карт включите JavaScript. Все сводные таблицы и маршруты выше доступны без него.</noscript></div>
    """
    return (body+'<script type="application/json" id="g-data">'+json.dumps(items, separators=(",",":"))+
            '</script><script>'+ (HERE/"grpo_maps.js").read_text(encoding="utf-8")+'</script>')
