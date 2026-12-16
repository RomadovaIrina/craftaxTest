"""Pair each GRPO checkpoint with its exact starting policy on the 60 iron maps."""
import csv

import grpo_sft60 as baseline
import grpo_spatial60 as job
import grpo_spatial60_report as repeat
from grpo_spatial_report import compare, counts, MODEL_NAMES, ARM_NAMES


MODELS = ("sft", *job.MODELS)
SUMMARY = baseline.OUT / "summary.json"


def match_plan(before, after):
    for key in ("rows","arms","goal","prompt","max_steps","temperature","generation"):
        if before[key] != after[key]:
            raise ValueError(f"Different evaluation condition: {key}")
    if set(before["grpo_init"]) != set(job.MODELS):
        raise ValueError("Missing starting policy")
    if any(v["policy_hash"] != before["initial_policy"] for v in before["grpo_init"].values()):
        raise ValueError("Different starting policy")


def load():
    spec, digest = job.read(baseline.PLAN), baseline.sha(baseline.PLAN)
    job.validate_plan(spec)
    match_plan(spec,job.read(job.PLAN))
    groups = repeat.collect()
    if repeat.replay_count(groups) != 360:
        raise ValueError("Incomplete GRPO audit")
    groups["sft"] = {}
    for row in spec["rows"]:
        path = baseline.path_for(row)
        runs = repeat.verify(job.read(path),row,"sft",digest)
        audit = job.read(baseline.AUDIT / path.name)
        lengths = {arm:r["steps"] for arm,r in runs.items()}
        if audit["digest"] != baseline.sha(path) or audit["steps"] != lengths:
            raise ValueError(f"Unverified SFT record {row['id']}")
        groups["sft"][row["id"]] = runs
    return groups


def stage(r):
    if r["iron"]:
        return "iron"
    for milestone in ("adjacent","ore","pick"):
        if r[milestone] is not None:
            return milestone
    return "no_pick"


def summarize(groups):
    from collections import Counter
    if len(groups["sft"]) != 60 or any(groups[m].keys() != groups["sft"].keys() for m in job.MODELS):
        raise ValueError("All 60 SFT and GRPO outcomes must be paired")
    result = {}
    for arm in job.ARMS:
        runs = {m:{k:game[arm] for k,game in groups[m].items()} for m in MODELS}
        pairs = {}
        for m in job.MODELS:
            d = compare(runs["sft"],runs[m])
            d["sft_stage_on_gain"] = dict(Counter(stage(runs["sft"][k]) for k in d["gains"]))
            d["grpo_stage_on_loss"] = dict(Counter(stage(runs[m][k]) for k in d["losses"]))
            pairs[m] = d
        same = {key:sorted(set.intersection(*(set(d[key]) for d in pairs.values()))) for key in ("gains","losses")}
        result[arm] = dict(counts={m:counts(g) for m,g in runs.items()}, pairs=pairs, shared=same)
    before = groups["sft"]
    nav = {a:compare({k:v["control"] for k,v in before.items()}, {k:v[a] for k,v in before.items()})
           for a in ("memory","search")}
    return dict(arms=result, sft_navigation=nav)


def export(groups):
    temp = baseline.OUT / "maps.tmp"
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode_id","map_seed","env_seed","gen_seed","model","arm","pick_step",
                         "ore_step","adjacent_step","iron_mined","total_steps","end","overrides",
                         "map_resets","iron_vs_sft","steps_vs_sft_joint_success"])
        for row in job.read(baseline.PLAN)["rows"]:
            eid = row["id"]
            for arm in job.ARMS:
                before = groups["sft"][eid][arm]
                for m in MODELS:
                    r = groups[m][eid][arm]
                    joint = r["iron"] and before["iron"]
                    writer.writerow([eid,row["map_seed"],row["env_seed"],row["gen_seed"],m,arm,
                                     r["pick"],r["ore"],r["adjacent"],int(r["iron"]),r["steps"],r["end"],
                                     len(r["overrides"]),r["resets"],int(r["iron"])-int(before["iron"]),
                                     r["steps"]-before["steps"] if joint else None])
    temp.replace(baseline.OUT / "maps.csv")


STYLES = [("#697484","o","--"),("#155abc","s","-"),("#007f68","D","-.")]


def chart(groups, summary, arm, image, steps=False):
    import matplotlib.pyplot as plt
    title = ARM_NAMES[arm]
    fig,ax = plt.subplots(figsize=(6.1,3.8))
    if steps:
        common = [k for k in groups["sft"] if all(groups[m][k][arm]["iron"] for m in MODELS)]
        x = range(len(common))
        ax.set_xticks(x,[key[-2:] for key in common],rotation=55,ha="right",fontsize=9)
        ax.set_xlabel("Номер карты")
        ax.set_ylabel("Шагов до добычи")
        title += f" · общих успехов {len(common)}"
    else:
        x = range(4)
        ax.set_xticks(x, ["Кирка","Видно руду","Рядом","Добыча"])
        ax.set(ylim=(0,60),yticks=range(0,61,10),ylabel="Карты из 60")
    for i, (m,(color,marker,style)) in enumerate(zip(MODELS,STYLES)):
        if steps:
            y = [groups[m][key][arm]["steps"] for key in common]
        else:
            y = [summary["arms"][arm]["counts"][m][k] for k in ("pick","ore","adjacent","iron")]
        ax.plot(x,y,label="GPT-2 до GRPO" if m=="sft" else MODEL_NAMES[m],color=color,
                marker=marker,ms=4 if steps else 9-2*i,linewidth=1.8,linestyle=style,
                markerfacecolor="white" if i<2 else color,markeredgewidth=1.5)
    if steps:
        largest = max((groups[m][k][a]["steps"] for a in ("control","search")
                       for k in groups["sft"] if all(groups[l][k][a]["iron"] for l in MODELS)
                       for m in MODELS),default=500)
        ax.set_ylim(0, 50 * (largest // 50 + 1))
    ax.set_title(title, fontsize=13, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.31 if steps else -.10),ncol=3,fontsize=9,
              frameon=False, handlelength=2.2, columnspacing=1.1)
    fig.tight_layout()
    return image(fig, title+" · GPT-2 до и после GRPO")


def fmt(value):
    return f"{value:+.1f}".replace(".",",").replace("-","−")


def paired_table(summary,tab):
    rows = []
    for arm in ("search","control","memory"):
        for m,d in summary["arms"][arm]["pairs"].items():
            rows.append([ARM_NAMES[arm],m[-1],d["b_only"],d["a_only"],fmt(100*d["diff"]),
                         f'{fmt(100*d["ci_low"])} … {fmt(100*d["ci_high"])}',
                         f'{d["mcnemar_p"]:.3f}'.replace(".",","),d["common"],
                         fmt(d["median_step_delta"]) if d["common"] else "—"])
    return tab(["Навигация","Сид","Выиграно","Потеряно","Δ п.п.","95% ДИ, п.п.","p",
                "Оба решили","Δ шагов"],rows)


def per_map(groups,tab,details):
    labels = {"no_pick":"Без кирки","pick":"Кирка","ore":"Видел","adjacent":"Рядом"}
    def result(r):
        return f'{r["steps"]} ✓' if r["iron"] else labels[stage(r)]
    out = ""
    for arm in ("search","control","memory"):
        rows = []
        for row in job.read(baseline.PLAN)["rows"]:
            key = row["id"]
            rows.append([key[-2:],row["map_seed"],*[result(groups[m][key][arm]) for m in MODELS]])
        out += details(ARM_NAMES[arm]+" · сравнение по 60 картам",
            "<p>✓ отмечает шаг добычи. Если агент не добыл железо, показан последний достигнутый этап.</p>"
            +tab(["№","Сид карты","GPT-2 до GRPO","GRPO · сид 0","GRPO · сид 1"],rows))
    return out


def transitions(groups, data, tab):
    rows = []
    for model,d in data["pairs"].items():
        for caption,key in (("Выигрыш · где застрял GPT-2 до GRPO","sft_stage_on_gain"),
                            ("Потеря · где застрял GPT-2 после GRPO","grpo_stage_on_loss")):
            row = d[key]
            rows.append([model[-1],caption,*[row.get(stage,0) for stage in ("no_pick","pick","ore","adjacent")]])
    out = """<h3>На каких этапах разошлись результаты</h3>
    <p>Для режима с памятью и поиском берём карты, на которых сменился исход. Для каждой такой карты
    отмечаем последний этап у модели, которая не добыла железо. Навигация не может исправить
    ошибки до изготовления кирки.</p>"""
    out += tab(["Сид","Смена исхода","Без кирки","Не увидел руду","Не подошёл","Не добыл вблизи"],rows)
    def trace(r):
        return " / ".join(str(t) if t else "—" for t in (r["pick"],r["ore"],r["steps"] if r["iron"] else None))
    examples = ("iron-04","iron-18","iron-01","iron-25")
    out += """<p>На картах <b>04 и 18</b> исходный GPT-2 не сделал каменную кирку, а оба варианта после
    GRPO добыли железо. На <b>01 и 25</b> исходный GPT-2 справился, оба сида GRPO проиграли.
    На карте 01 сид 1 изготовил кирку быстрее исходной модели, но увидел руду только на шаге 239.
    Ранняя кирка сама по себе успеха не гарантирует.</p>
    <p class="g-note">В ячейках указаны шаги изготовления кирки, первого наблюдения руды после неё и добычи.
    Прочерк означает, что событие не произошло. Примеры выбраны после просмотра траекторий.</p>"""
    return out + tab(["№","GPT-2 до GRPO","GRPO · сид 0","GRPO · сид 1"],
                     [[k[-2:],*[trace(groups[m][k]["search"]) for m in MODELS]] for k in examples])


def interpretation(result):
    p = result["arms"]["search"]
    gains = [p["pairs"][m]["b_only"]-p["pairs"][m]["a_only"] for m in job.MODELS]
    same = p["shared"]
    return f"""<p><b>Оба сида GRPO обошли исходный GPT-2 только с активным поиском.</b>
    При одинаковой памяти и поиске разница после обучения составила
    <b>{gains[0]:+d} и {gains[1]:+d}</b> по числу решённых карт. С одной памятью и без помощи
    обе версии после GRPO уступили исходному GPT-2. Если сравнить лучшие наблюдавшиеся режимы,
    до GRPO одна память дала 33/60, после GRPO память с поиском дала 35/60 и 34/60.
    В этом последнем сравнении менялись одновременно веса и навигация.</p>
    <p>Поиск поверх памяти изменил счёт исходной модели с 33 до 31. У каждого сида GRPO он
    добавил по четыре успеха. На этих картах навигация по-разному повлияла на три модели.
    В парном сравнении до и после GRPO с поиском доверительные интервалы включают ноль
    (p = 0,481 и 0,648). Устойчивый выигрыш от обучения остаётся под вопросом.</p>
    <p>При включённом поиске каждый сид выиграл у исходной модели на 11 картах.
    Из них {len(same["gains"])} совпали. Сид 0 потерял 7 прежних успехов, сид 1 — 8.
    Из этих потерь совпали {len(same["losses"])}.
    На <a href="#grpo-spatial">предыдущих 40 картах</a> с памятью и поиском все три модели
    показали одинаковый итог 23/40. Две серии приведены отдельно.</p>"""


def chapter(tab,details,image):
    result = job.read(SUMMARY)
    groups = load()
    if (result["plan"] != baseline.sha(baseline.PLAN) or result["grpo_plan"] != baseline.sha(job.PLAN)
            or any(result[k] != v for k,v in summarize(groups).items())):
        raise ValueError("Stale SFT comparison")
    def plots(steps):
        return '<div class="g-plots">'+''.join(
            chart(groups,result,a,image,steps) for a in ("control","search"))+'</div>'
    rows = []
    for a,data in result["arms"].items():
        counts_by_model = data["counts"]
        rows.append([ARM_NAMES[a],*[counts_by_model[m]["iron"] for m in MODELS],
                     *[f'{data["pairs"][m]["b_only"]-data["pairs"][m]["a_only"]:+d}' for m in job.MODELS]])
    out = """<p class="g-lead">Сколько карт добавило обучение, если оставить навигацию одинаковой?
    В каждой строке один и тот же GPT-2 до обучения с подкреплением и после двух запусков GRPO.
    У каждого варианта одни и те же 60 карт с целью добыть железо.</p>"""
    out += tab(["Навигация","До GRPO","Сид 0","Сид 1","Δ карт · сид 0","Δ карт · сид 1"],rows)
    out += interpretation(result)
    out += "<h3>От кирки до добычи</h3>"+plots(False)
    out += """<p>Память накапливает наблюдения с первого шага. Контроллер получает право менять движение
    только после изготовления каменной кирки. Поэтому внутри одной модели число кирок одинаково
    во всех трёх режимах. Увидеть руду и подойти к ней нужно после изготовления кирки.</p>"""
    c = result["arms"]["search"]["counts"]
    out += tab(["С памятью и поиском","Кирка","Увидел","Подошёл","Добыл","Успех после кирки"],
               [["GPT-2 до GRPO" if m=="sft" else MODEL_NAMES[m],
                 *[c[m][k] for k in ("pick","ore","adjacent","iron")],
                 f'{c[m]["iron"]}/{c[m]["pick"]}'] for m in MODELS])
    out += transitions(groups,result["arms"]["search"],tab)
    out += "<h3>Какие успехи сохранились после обучения</h3>"+paired_table(result,tab)
    out += """<p class="g-note">Выиграно — после GRPO агент добыл железо там, где исходная модель не справилась.
    Потеряно — обратный переход. Δ шагов — медиана разности «после минус до» на общих успехах каждой пары.
    Отрицательное значение означает, что после GRPO понадобилось меньше шагов. 95% интервалы рассчитаны парным
    бутстрэпом по картам с 10 000 выборок, p — двусторонний точный тест Мак-Немара без поправки на
    множественные сравнения.</p>"""
    out += "<h3>Шаги на картах, где железо добыли все три модели</h3>"+plots(True)
    out += per_map(groups,tab,details)
    out += details("Как сравнивали веса и проверяли результаты",f"""<p>Хеш начальных параметров обоих
    запусков совпадает с хешем GPT-2 после обучения на демонстрациях GPT-OSS
    (<code>{job.read(baseline.PLAN)["initial_policy"]}</code>). После GRPO взяты последние веса обоих сидов.
    Совпадают сиды карт, событий среды и генерации, цель, промпт student-v3, температура 1, свободная
    генерация и лимит 500 шагов. После изменения ответа дальнейшая последовательность случайных
    выборов может расходиться. Контроллер видит локальные наблюдения и последнее действие без координат симулятора.</p>
    <p>Проверили 180 новых траекторий GPT-2 повторным проигрыванием действий со сбросом среды и
    сопоставили их с 360 уже проверенными траекториями GRPO. Условия с поиском и памятью —
    основное сравнение. Для каждого сида использовали общий исходный GPT-2. Сиды не объединяли в
    выборку из 120 карт. Это дополнительный анализ одной цели на знакомых картах, с одним сидом генерации на карту.</p>
    <p>Данные по всем трём моделям и режимам — <a href="runs/grpo_sft60/maps.csv">таблица из 540 строк</a>.
    Расчёт — <code>scripts/grpo_sft60.py</code> и <code>scripts/grpo_sft60_report.py</code>.</p>""")
    return out


def finish():
    groups = load()
    result = summarize(groups)
    export(groups)
    baseline.save(SUMMARY,dict(plan=baseline.sha(baseline.PLAN),grpo_plan=baseline.sha(job.PLAN),
                               n_maps=60, replayed=540, **result))
    for arm, panel in result["arms"].items():
        print(arm, panel["counts"])
        for m,d in panel["pairs"].items():
            print(m, {k:v for k,v in d.items() if k not in ("gains","losses")})
        print(panel["shared"])


if __name__ == "__main__":
    finish()
