"""Verify the frozen paired panel before computing any navigation comparisons."""
import csv
import json
import statistics
import sys
from pathlib import Path

import grpo_spatial as job

sys.path.insert(0, str(job.ROOT / "src"))
from clat.metrics import paired_comparison
from clat.env import ACTION_IDS


MODEL_NAMES = {"sft": "До RL", "slow_s0": "GRPO · сид 0", "slow_s1": "GRPO · сид 1"}
ARM_NAMES = {"control": "Без помощи", "memory": "Память", "search": "Память + поиск"}
SPLIT_NAMES = {"confirm": "Новые", "final": "Исходные", "all": "Все"}
MOVES = {ACTION_IDS[a] for a in ("LEFT", "RIGHT", "UP", "DOWN")}


def verify(record, digest, case, label):
    row = case["models"][label]
    if (record["plan"], record["id"], record["model"], record["key"]) != (
            digest, case["id"], label, row["key"]):
        raise ValueError(f"Unpaired result: {case['id']} {label}")
    runs = record["results"]
    control = runs["control"]
    if (control["overrides"] or control["iron"] != row["won"] or
            control["actions"] != [step[0] for step in row["log"]]):
        raise ValueError("Wrong baseline trajectory")
    for arm in job.ARMS:
        r = runs[arm]
        if r["pick"] != row["pick"] or not (0 < r["steps"] == len(r["actions"]) <= 500):
            raise ValueError("Inconsistent pickaxe or episode length")
        # A movement override must be the first point at which the histories differ.
        n = r["overrides"][0][0] - 1 if r["overrides"] else None
        if r["actions"][:n] != control["actions"][:n] or (n is None and r != control):
            raise ValueError("Non-identical prefix")
        if n is not None and r["overrides"][0][1] != control["actions"][n]:
            raise ValueError("Wrong sampled action at fork")
        for t, raw, move in r["overrides"]:
            if not r["pick"] or t <= r["pick"] or move not in MOVES or raw == move or r["actions"][t-1] != move:
                raise ValueError("Invalid override")
        if (r["iron"] and not r["adjacent"] or r["adjacent"] and not r["ore"] or
                r["ore"] and (not r["pick"] or r["ore"] <= r["pick"])):
            raise ValueError("Inconsistent iron milestones")
    return runs


def load():
    plan = json.loads(job.PLAN.read_bytes())
    digest = job.sha(job.PLAN)
    if not all(job.sha(job.ROOT / p) == h for p,h in plan["hashes"].items()):
        raise ValueError("Protocol changed")
    cache = json.loads(job.data.CACHE.read_bytes())
    out = {}
    seen = set()
    for case in plan["cases"]:
        eid, seed = case["id"], case["models"]["sft"]["key"][1]
        if seed in seen or eid in out:
            raise ValueError("Duplicated map")
        seen.add(seed)
        out[eid] = dict(seed=seed, split=case["split"])
        for model in MODEL_NAMES:
            path = job.OUT / f"{eid}_{model}.json"
            rec = json.loads(path.read_bytes())
            if rec["key"] != case["models"]["sft"]["key"]:
                raise ValueError("Mismatched map, environment or generation seed")
            runs = verify(rec, digest, case, model)
            ctrl = runs["control"]
            original = cache[f"{model}/{eid}"]
            if (original["IRON"] != ctrl["ore"] or
                    original["digest"] != job.data.trajectory_key(dict(key=rec["key"],actions=ctrl["actions"]))):
                raise ValueError("Baseline failed independent replay check")
            out[eid][model] = runs
    if len(seen) != 40 or any(sum(r["split"] == s for r in out.values()) != 20 for s in job.data.SPLITS):
        raise ValueError("Both panels must be complete")
    return out


def counts(group):
    return dict(pick=sum(bool(r["pick"]) for r in group.values()),
                ore=sum(bool(r["ore"]) for r in group.values()),
                adjacent=sum(bool(r["adjacent"]) for r in group.values()),
                iron=sum(r["iron"] for r in group.values()),
                changed=sum(bool(r["overrides"]) for r in group.values()),
                overrides=sum(len(r["overrides"]) for r in group.values()))


def compare(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError("Need paired maps")
    outcomes = lambda g: {k:r["iron"] for k,r in g.items()}
    d = paired_comparison(outcomes(a), outcomes(b))
    both = [k for k in a if a[k]["iron"] and b[k]["iron"]]
    d.update(common=len(both), median_step_delta=statistics.median(
        b[k]["steps"]-a[k]["steps"] for k in both) if both else None,
        gains=[k for k in a if b[k]["iron"] and not a[k]["iron"]],
        losses=[k for k in a if a[k]["iron"] and not b[k]["iron"]])
    return d


def summarize(results):
    out = {}
    for split in SPLIT_NAMES:
        panel = {k:r for k,r in results.items() if split == "all" or r["split"] == split}
        stats = out[split] = {}
        for model in MODEL_NAMES:
            g = {a:{k:r[model][a] for k,r in panel.items()} for a in job.ARMS}
            stats[model] = dict(n=len(panel), arms={a:counts(rows) for a,rows in g.items()})
            if split == "all":
                stats[model].update(search_control=compare(g["control"], g["search"]),
                    memory_control=compare(g["control"], g["memory"]),
                    search_memory=compare(g["memory"], g["search"]))
                if model != "sft":
                    stats[model]["vs_sft_search"] = compare(
                        {k:r["sft"]["search"] for k,r in panel.items()}, g["search"])
    return out


def continuation_check(records):
    evidence = json.loads((job.OUT / "continuation.json").read_bytes())
    expected = {(eid,m,r[m]["control"]["pick"]+1) for eid,r in records.items() for m in MODEL_NAMES
                if r[m]["control"]["pick"] and r[m]["control"]["pick"] < r[m]["control"]["steps"]}
    got = {(r["id"],r["model"],r["tick"]) for r in evidence["checks"] if r["action_ok"] and r["length_ok"]}
    if got != expected or len(evidence["checks"]) != len(expected) or evidence["plan"] != job.sha(job.PLAN):
        raise ValueError("Check policy continuation with scripts/check_grpo_spatial.py")
    return len(got)


def chart(panel, label, image):
    import matplotlib.pyplot as plt
    title = MODEL_NAMES[label]
    fig, ax = plt.subplots(figsize=(6, 3.65))
    for arm, color, marker, style, size in zip(job.ARMS, ("#586881","#155abc","#007f68"),
                                              ("o","s","D"), ("--","-","-."), (10,7,4)):
        count = panel[label]["arms"][arm]
        ax.plot(range(4), [count[k] for k in ("pick","ore","adjacent","iron")],
                label=ARM_NAMES[arm], color=color, linestyle=style, linewidth=2,
                marker=marker, markersize=size, markerfacecolor="white" if size != 4 else color,
                markeredgewidth=1.6)
    ax.set_xticks(range(4), ["Кирка","Видно руду","Рядом","Добыча"])
    total = panel[label]["n"]
    ax.set(ylim=(0,total), yticks=range(0,total+1,5 if total <= 40 else 10), ylabel=f"Карты из {total}")
    ax.set_title(title, fontsize=14, loc="left")
    ax.legend(loc="lower center", ncol=3, frameon=False, handlelength=2.2, fontsize=9, columnspacing=1.1)
    fig.tight_layout()
    return image(fig, title+" · от каменной кирки до добычи железа")


def paired_steps(records, label, image, short_ids=False):
    import matplotlib.pyplot as plt
    both = [r for r in records.values() if all(r[label][a]["iron"] for a in job.ARMS)]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for arm, color, marker, style in zip(job.ARMS, ("#586881","#155abc","#007f68"),
                                         ("o","s","D"), ("--","-","-.")):
        ax.plot(range(len(both)), [r[label][arm]["steps"] for r in both], label=ARM_NAMES[arm],
                color=color, linestyle=style, linewidth=1.6, marker=marker, markersize=4)
    if short_ids:
        ax.set_xticks(range(len(both)), [r["short"] for r in both], rotation=60, ha="right", fontsize=8)
        ax.set_xlabel("Номер карты в исходном списке")
    else:
        ax.set_xticks(range(len(both)), [str(r["seed"]) for r in both], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Шагов до добычи железа")
    shared_max = max((r[m][a]["steps"] for r in records.values() for m in job.MODELS[:2]
                      if all(r[m][arm]["iron"] for arm in job.ARMS) for a in job.ARMS), default=500)
    ax.set_ylim(0, 50 * (shared_max // 50 + 1))
    ax.set_title(f"{MODEL_NAMES[label]} · {len(both)} общих успехов", fontsize=13, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.35), ncol=3, frameon=False,
              handlelength=2.2, fontsize=9, columnspacing=1.1)
    fig.tight_layout()
    return image(fig, MODEL_NAMES[label]+" · шаги до добычи на одних и тех же картах")


def cases(records, tab):
    selected = (30070330, 30166609, 30104555)
    by_seed = {r["seed"]:r for r in records.values()}
    def timeline(r):
        return " / ".join(str(t) if t else "—" for t in (r["ore"],r["adjacent"],r["steps"] if r["iron"] else None))
    rows = []
    for seed in selected:
        for label in job.MODELS[:2]:
            runs = by_seed[seed][label]
            rows.append([seed, label[-1], runs["control"]["pick"], *[timeline(runs[a]) for a in job.ARMS]])
    return """<h3>Одинаковый счёт на разных картах</h3>
    <p>Из шести новых успехов каждого сида совпали только два. На карте <b>30070330</b> обе модели видели
    руду, но не подошли. Маршрута по памяти хватило обеим. На <b>30166609</b> обеим понадобился активный поиск.</p>
    <p>На <b>30104555</b> у сида 0 поиск вывел агента к железу к 165-му шагу. У сида 1
    исходный маршрут уже вёл к успеху. Память сократила его с 224 до 212 шагов, а при активном поиске
    эпизод закончился на шаге 161 без единого наблюдения руды после изготовления кирки.</p>
    <p class="g-note">В ячейках указаны шаги трёх событий по порядку — увидел руду, подошёл вплотную, добыл.
    Прочерк означает, что событие не произошло.</p>"""+tab(
        ["Карта","Сид","Кирка",*ARM_NAMES.values()],rows)


def details_by_map(records, tab, details):
    def result(r):
        return f'{r["steps"]} ✓' if r["iron"] else (
            "Рядом" if r["adjacent"] else "Видел" if r["ore"] else "Кирка" if r["pick"] else "Без кирки")
    out = ""
    for split in job.data.SPLITS:
        rows = []
        for eid, row in records.items():
            if row["split"] != split:
                continue
            for label, name in MODEL_NAMES.items():
                r = row[label]
                rows.append([row["seed"], name, r["control"]["pick"] or "—",
                             *[result(r[a]) for a in job.ARMS], len(r["search"]["overrides"])])
        out += details(SPLIT_NAMES[split]+" карты · все 20 маршрутов для каждой модели",
              "<p>✓ и число показывают шаг добычи. В остальных ячейках указан последний достигнутый этап. "
              "Последний столбец показывает, сколько решений модели заменил контроллер с поиском.</p>"+
              tab(["Карта","Модель","Шаг кирки",*ARM_NAMES.values(),"Замены"], rows))
    return out


def export_maps(records):
    with (job.OUT / "maps.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["panel", "episode_id", "map_seed", "model", "arm", "pick_step",
                         "ore_step", "adjacent_step", "iron_mined", "total_steps", "overrides", "map_resets"])
        for eid, rec in records.items():
            for label in MODEL_NAMES:
                for arm in ARM_NAMES:
                    r = rec[label][arm]
                    writer.writerow([rec["split"], eid, rec["seed"], label, arm, r["pick"], r["ore"],
                                     r["adjacent"], int(r["iron"]), r["steps"], len(r["overrides"]), r["resets"]])


def chapter(tab, details, image):
    records = load()
    checked = continuation_check(records)
    summary = summarize(records)
    pooled = summary["all"]
    def iron(m, a):
        return pooled[m]["arms"][a]["iron"]
    def cards(m):
        d = pooled[m]["search_control"]
        return f"""<div><h3>{MODEL_NAMES[m]} · добыли железо</h3>
        <b>{iron(m,"control")} → {iron(m,"memory")} → {iron(m,"search")} <span>из 40</span></b>
        <p>Память с поиском относительно контроля. Новых успехов — {d["b_only"]}, потерянных — {d["a_only"]}.</p></div>"""
    out = """<p class="g-lead">Помогает ли навигация агенту, который уже сделал каменную кирку?
    Проверили те же 40 карт с целью добыть железо из двух серий GRPO. Веса GPT-2 заморожены.
    В каждой строке один и тот же агент играет без помощи, с памятью и с памятью плюс поиском.</p>"""
    out += '<div class="g-summary">'+''.join(cards(m) for m in job.MODELS[:2])+'</div>'
    out += f"""<p>У GPT-2 до RL на тех же картах получилось <b>{iron("sft","control")} → {iron("sft","memory")} → {iron("sft","search")} из 40</b>.
    Вклад обучения оцениваем при одинаковой навигации. Выигрыш от самого контроллера
    измеряем внутри каждой модели. Оба сида проходят одни и те же карты, поэтому складывать их как 80 независимых испытаний нельзя.</p>"""
    out += """<h3>Где меняется результат</h3>
    <p>Память хранит видимые клетки и строит путь к замеченной руде. Поиск добавляет движение
    к границе изученной области, отдавая приоритет участкам рядом с камнем. После первого
    наблюдения руды с киркой поиск границы прекращается. У соседней с рудой клетки
    модель сама выбирает, куда повернуться и когда выполнить <code>DO</code>.</p>"""
    out += '<div class="g-plots">'+''.join(chart(pooled,m,image) for m in job.MODELS[:2])+'</div>'
    out += tab(["Модель","Кирка","Видно руду","Рядом с рудой","Добыли","Новые 20 · добыли","Исходные 20 · добыли"],
               [[name, pooled[m]["arms"]["control"]["pick"],
                 *[" → ".join(str(summary[s][m]["arms"][a][metric]) for a in job.ARMS)
                   for s,metric in (("all","ore"),("all","adjacent"),("all","iron"),("confirm","iron"),("final","iron"))]]
                for m,name in MODEL_NAMES.items()])
    out += """<p class="g-note">Числа идут в порядке «без помощи → память → память с поиском».
    Видимость и соседство считаются с первого наблюдения после изготовления каменной кирки.
    Контроллер меняет только перемещения после этого момента.</p>"""
    out += """<p><b>Память сохранила все прежние успехи</b> и добавила по три добычи каждому сиду.
    С активным поиском итоговый выигрыш вырос до пяти карт из 40 (+12,5 п.п.). Оба сида потеряли
    по одному старому успеху. В каждой паре точный тест Мак-Немара даёт p = 0,125.
    На таком числе карт остаётся неопределённость в величине и устойчивости эффекта.</p>
    <p>В этом опыте все подходы вплотную с киркой закончились добычей. При этом у сида 0
    контроллер с поиском заменил 1 389 решений модели, у сида 1 — 1 078. С одной памятью потребовалось
    112 и 89 замен. Заметную часть пути агент проходит по заданному правилу. При одинаковой помощи
    GRPO сравнялся с GPT-2 до RL по числу успехов.</p>"""
    out += cases(records,tab)
    out += """<h3>Сколько шагов удалось сэкономить</h3>
    <p>На картах, где и контроль, и вариант с поиском добыли железо, медиана разности составила
    −15 шагов у сида 0 и −6 у сида 1. Для каждого сида на графике оставлены только общие успехи
    всех трёх вариантов. Порядок карт соответствует спискам эпизодов.</p>"""
    out += '<div class="g-plots">'+''.join(paired_steps(records,m,image) for m in job.MODELS[:2])+'</div>'
    rows = []
    for m,name in MODEL_NAMES.items():
        for key, desc in (("memory_control","Память к контролю"),("search_memory","Поиск к памяти"),
                          ("search_control","Оба к контролю")):
            d = pooled[m][key]
            rows.append([name, desc, d["b_only"], d["a_only"], f'{d["b_only"]-d["a_only"]:+d}',
                         f'{100*d["ci_low"]:+.1f} … {100*d["ci_high"]:+.1f}',
                         f'{d["mcnemar_p"]:.3f}', d["common"],
                         f'{d["median_step_delta"]:+g}' if d["common"] else "—"])
    out += details("Парные сравнения, интервалы и шаги до добычи",
        tab(["Модель","Сравнение","В плюс","В минус","Итого","95% ДИ, п.п.","p","Оба решили","Δ шагов"],rows)
        +"""<p class="g-note">Для каждой пары подсчитаны карты, на которых исход изменился в одну или другую сторону.
        Δ шагов — медиана разности на картах, где оба варианта добыли железо. Отрицательная разность означает ускорение.
        Интервал получен парным бутстрэпом по картам, 10 000 выборок. Двусторонний точный тест Мак-Немара,
        без поправки на множественные сравнения. Все сравнения здесь поисковые.</p>""")
    out += details_by_map(records, tab, details)
    out += details("Условия и проверка воспроизводимости",f"""<p>Сравнили GPT-2 до RL и последние веса двух запусков
        GRPO с наградой 0/1 и скоростью обучения 10⁻⁶. Сохранили исходные сиды карты, среды и генерации,
        цель <code>collect_iron</code>, промпт student-v3, температуру 1, свободную генерацию и предел 500 шагов.
        Обе панели уже анализировали, поэтому это дополнительная проверка гипотезы на известных картах.</p>
        <p>Контроллер совмещает соседние наблюдения 9 × 11 по последнему действию и совпадению освещённых клеток.
        При неоднозначном сдвиге он забывает карту. Абсолютные координаты, состояние симулятора
        и будущие действия недоступны. Подцель кирки и выбор из 43 готовых названий действий из
        <a href="#active-perception">предыдущей серии на 60 картах</a> здесь отключены.</p>
        <p>До первого изменённого действия воспроизводили сохранённые ответы с проверкой исхода каждого шага и
        восстановлением состояния генератора по числу токенов. После расхождения заново генерировали ответы
        на CPU на каждом шаге, включая шаги с заменой движения. В независимой проверке первого ответа после кирки
        действие и число токенов совпали с архивом в {checked} из {checked} случаев. После расхождения
        разная длина ответов может менять дальнейшую последовательность случайных выборов.</p>
        <p>Расчёт и проверка — <code>scripts/grpo_spatial.py</code>, <code>scripts/check_grpo_spatial.py</code>
        и <code>scripts/grpo_spatial_report.py</code>. Сводка и действия по картам хранятся в <code>runs/grpo_spatial/</code>.</p>""")
    return out


if __name__ == "__main__":
    records = load()
    summary = summarize(records)
    job.save(job.OUT / "summary.json", dict(plan=job.sha(job.PLAN), continuation_checks=continuation_check(records),
                                           panels=summary))
    export_maps(records)
    for split, panel in summary.items():
        for label, item in panel.items():
            print(split, label, [list(item["arms"][a].values())[:4] for a in job.ARMS])
            if "search_control" in item:
                for name in ("search_control","memory_control","search_memory","vs_sft_search"):
                    if name in item:
                        print(name, {k:v for k,v in item[name].items() if k not in ("gains","losses")})
