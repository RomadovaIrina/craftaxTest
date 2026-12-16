"""Analysis of the 60-map repeat. Never pool training seeds or mix the old slot protocol."""
from __future__ import annotations

import argparse
import csv
import time

import grpo_spatial60 as job
import grpo_spatial_report as previous


def verify(rec, row, model, digest):
    if rec["row"] != row or rec["model"] != model or rec["plan"] != digest:
        raise ValueError(f"Unpaired result {row['id']} {model}")
    runs = rec["results"]
    if set(runs) != set(job.ARMS) or runs["control"]["overrides"]:
        raise ValueError("Invalid arms or overridden control")
    base = runs["control"]
    for arm, result in runs.items():
        actions, edits = result["actions"], result["overrides"]
        pick, ore, near = (result[k] for k in ("pick","ore","adjacent"))
        if result["pick"] != base["pick"] or not 1 <= result["steps"] == len(actions) <= 500:
            raise ValueError("Wrong length or different pickaxe trajectory")
        if result["end"] not in ("goal","env","limit") or (result["end"] == "limit" and len(actions) != 500):
            raise ValueError("Invalid episode ending")
        if (result["iron"] and not near) or (near and not ore) or (ore and not pick):
            raise ValueError("Missing milestone")
        if ((pick and not 1 <= pick <= len(actions)) or (ore and not pick < ore <= len(actions))
                or (near and not ore <= near <= len(actions))):
            raise ValueError("Invalid event ordering")
        if not edits:
            if result != base:
                raise ValueError("Different outcome with identical history")
            continue
        idx = edits[0][0] - 1
        if not 0 <= idx < len(base["actions"]) or actions[:idx] != base["actions"][:idx]:
            raise ValueError("Control prefix differs before intervention")
        if base["actions"][idx] != edits[0][1]:
            raise ValueError("Wrong sampled action at branch")
        last = pick or 0
        for t, raw, move in edits:
            if (not pick or not last < t <= len(actions) or move not in previous.MOVES
                    or raw == move or move != actions[t-1]):
                raise ValueError("Invalid navigation override")
            last = t
    return runs


def collect(complete=True):
    spec, digest = job.read(job.PLAN), job.ref.sha(job.PLAN)
    if complete:
        job.validate_plan(spec)
        old = job.read(job.ref.PLAN)
        job.validate_rows(spec["rows"], {r["models"]["sft"]["key"][1] for r in old["cases"]})
    groups = {m:{} for m in job.MODELS}
    for row in spec["rows"]:
        for model in job.MODELS:
            path = job.result_path(row, model)
            if not complete and not path.exists():
                continue
            groups[model][row["id"]] = verify(job.read(path), row, model, digest)
    return groups


def summarize(groups):
    stats = {}
    for model in job.MODELS:
        panel = groups[model]
        if len(panel) != 60 or panel.keys() != groups[job.MODELS[0]].keys():
            raise ValueError("Both models must finish all 60 maps")
        g = {a:{k:r[a] for k,r in panel.items()} for a in job.ARMS}
        stats[model] = dict(n=len(panel), arms={a:previous.counts(items) for a,items in g.items()})
        for a,b in (("control","search"),("control","memory"),("memory","search")):
            pair = previous.compare(g[a], g[b])
            pair["gain_from_unseen"] = [k for k in pair["gains"] if not g[a][k]["ore"]]
            pair["gain_from_seen"] = [k for k in pair["gains"] if g[a][k]["ore"]]
            stats[model][b+"_"+a] = pair
    return stats


def export_maps(groups):
    temp = job.OUT / "maps.tmp"
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode_id","map_seed","env_seed","gen_seed","model","arm","pick_step",
                         "ore_step","adjacent_step","iron_mined","total_steps","end","overrides","map_resets"])
        for row in job.read(job.PLAN)["rows"]:
            for label in job.MODELS:
                for arm in job.ARMS:
                    r = groups[label][row["id"]][arm]
                    writer.writerow([row["id"],row["map_seed"],row["env_seed"],row["gen_seed"],label,arm,
                                     r["pick"],r["ore"],r["adjacent"],int(r["iron"]),r["steps"],r["end"],
                                     len(r["overrides"]),r["resets"]])
    temp.replace(job.OUT / "maps.csv")


def progress():
    groups = collect(complete=False)
    common = set.intersection(*(set(g) for g in groups.values()))
    print(time.strftime("%H:%M:%S"), len(common), "maps completed on both seeds")
    for m, g in groups.items():
        print(m, len(g), "completed")
        for a in job.ARMS:
            r = previous.counts({k:v[a] for k,v in g.items() if k in common})
            print(a, r["pick"],r["ore"],r["adjacent"],r["iron"])


def replay_count(groups):
    verified = 0
    for row in job.read(job.PLAN)["rows"]:
        for label in job.MODELS:
            path = job.result_path(row, label)
            audit = job.read(job.OUT / "replay" / path.name)
            lengths = {arm:r["steps"] for arm,r in groups[label][row["id"]].items()}
            if audit["digest"] != job.ref.sha(path) or audit["steps"] != lengths:
                raise ValueError(f"Stale replay {path.name}")
            verified += len(lengths)
    return verified


def paired_table(stats, tab):
    rows = []
    for model in job.MODELS:
        for key, desc in (("search_control","Оба к контролю"),("memory_control","Память к контролю"),
                          ("search_memory","Поиск к памяти")):
            d = stats[model][key]
            rows.append([model[-1], desc, d["b_only"], d["a_only"], f'{d["diff"]*100:+.1f}',
                         f'{100*d["ci_low"]:+.1f} … {100*d["ci_high"]:+.1f}', f'{d["mcnemar_p"]:.3f}',
                         d["common"], f'{d["median_step_delta"]:+g}' if d["common"] else "—"])
    return tab(["Сид","Сравнение","Выиграно","Потеряно","Δ п.п.","95% ДИ, п.п.","p",
                "Оба решили","Δ шагов"], rows)


def per_map(groups, tab, details):
    def result(r):
        if r["iron"]:
            return f'{r["steps"]} ✓'
        return "Рядом" if r["adjacent"] else "Видел" if r["ore"] else "Кирка" if r["pick"] else "Без кирки"
    text = ""
    for model in job.MODELS:
        rows = []
        for row in job.read(job.PLAN)["rows"]:
            arms = groups[model][row["id"]]
            rows.append([row["id"][-2:], row["map_seed"], arms["control"]["pick"] or "—",
                         *[result(arms[a]) for a in job.ARMS], len(arms["search"]["overrides"])])
        text += details("Сид "+model[-1]+" · все 60 карт",
            "<p>✓ отмечает шаг добычи. В остальных ячейках указан последний достигнутый этап. "
            "Замены показывают число действий, изменённых контроллером с поиском.</p>"+
            tab(["№","Сид карты","Шаг кирки",*previous.ARM_NAMES.values(),"Замены"],rows))
    return text


def examples(groups, tab):
    examples = (("iron-18", "slow_s0"), ("iron-18", "slow_s1"),
                ("iron-20", "slow_s0"), ("iron-01", "slow_s1"))
    def timeline(r):
        return " / ".join(str(t) if t else "—" for t in (r["ore"], r["adjacent"], r["steps"] if r["iron"] else None))
    rows = []
    for key, model in examples:
        runs = groups[model][key]
        rows.append([key[-2:],model[-1],runs["control"]["pick"],*[timeline(runs[a]) for a in job.ARMS],
                     len(runs["search"]["overrides"])])
    return """<h3>Почему поиск помогает на одних картах и мешает на других</h3>
    <p>На карте <b>18</b> обе модели без помощи закончили игру, так и не увидев руду после кирки.
    Поиск изменил всего три действия у сида 0 и пять у сида 1. Обе новые траектории привели к добыче.
    На карте <b>20</b> у сида 0 руда была видна сразу после изготовления кирки.
    Там хватило маршрута к известной цели, дополнительный поиск не понадобился.</p>
    <p>На карте <b>01</b> у сида 1 контроль добыл железо на шаге 106. Поиск изменил первое же действие
    после кирки, на шаге 46. Агент увидел руду только на шаге 239. Через восемь шагов игра закончилась,
    а подойти к руде он не успел. Это один из рисков раннего переключения на поиск — можно уйти с удачного маршрута.</p>
    <p class="g-note">Числа в ячейках — шаги первого наблюдения руды, подхода и добычи. В последнем
    столбце указано число замен действий в варианте с поиском. Примеры выбраны после просмотра результатов.</p>"""+tab(
        ["№","Сид","Кирка",*previous.ARM_NAMES.values(),"Замены"],rows)


def chapter(tab, details, image):
    groups = collect()
    checked = replay_count(groups)
    result = job.read(job.OUT / "summary.json")
    if (result["plan"] != job.ref.sha(job.PLAN) or result["replayed"] != checked or
            result["models"] != summarize(groups)):
        raise ValueError("Rebuild grpo_spatial60_report.py")
    stats = result["models"]
    reference = job.read(job.ref.OUT / "summary.json")["panels"]["all"]
    def card(m):
        d = stats[m]["search_control"]
        counts = " → ".join(str(stats[m]["arms"][arm]["iron"]) for arm in job.ARMS)
        return f"""<div><h3>GRPO · сид {m[-1]} · добыли железо</h3>
        <b>{counts} <span>из 60</span></b>
        <p>Память и поиск вместе дали {100*d["diff"]:+.1f} п.п. к контролю.
        На предыдущих 40 картах разница составила {100*reference[m]["search_control"]["diff"]:+.1f} п.п.</p></div>"""
    out = """<p class="g-lead">Проверили, повторится ли эффект навигации на другом наборе карт.
    Взяли все 60 карт из опыта без координат симулятора и сохранили сиды среды и генерации.
    Эти карты не пересекаются с предыдущими 40. Стрелки показывают три варианта игры
    — без помощи, с памятью, с памятью и активным поиском.</p>"""
    out += '<div class="g-summary">'+''.join(card(m) for m in job.MODELS)+'</div>'
    out += """<p><b>На 60 картах направление эффекта сохранилось для обоих сидов.</b>
    Память и поиск вместе дали 7 дополнительных добыч у сида 0 и 4 у сида 1.
    Отдельный вклад поиска поверх памяти составил по 4 успеха. У обоих сидов ровно на четырёх
    дополнительных картах агент увидел руду после кирки. Как и в первой серии, каждый подход
    вплотную к руде с киркой закончился добычей.</p>
    <p>Разница с контролем не достигла порога 0,05 по точному тесту Мак-Немара
    (p = 0,065 и 0,344). У обоих сидов выигрыш совпал только на картах 18 и 46.
    Результат говорит в пользу дальнейшей проверки навигации. Он не устанавливает
    преимущество обучения GRPO, поскольку здесь меняли только внешнюю помощь уже обученной модели.</p>"""
    out += """<p>Для сравнения с предыдущими 40 картами сохранили свободную генерацию и одну цель
    <code>collect_iron</code> от начала до конца. В <a href="#active-perception">более раннем опыте на этих 60 картах</a>
    агент получал подцель кирки, выбирал из 43 названий действий и даже в контрольном варианте
    имел навигатор после кирки. Его 31/60 относится к другому протоколу.</p>"""
    out += '<div class="g-plots">'+''.join(previous.chart(stats,m,image) for m in job.MODELS)+'</div>'
    rows = []
    for m in job.MODELS:
        for a in job.ARMS:
            r = stats[m]["arms"][a]
            rows.append([m[-1],previous.ARM_NAMES[a],r["pick"],r["ore"],r["adjacent"],r["iron"],
                         f'{100*r["iron"]/60:.1f}%',r["changed"],r["overrides"]])
    out += tab(["Сид","Помощь","Кирка","Увидел","Подошёл","Добыл","Успех","Карт с заменами","Замен"],rows)
    out += """<p class="g-note">Во всех вариантах навигация может изменить только направление движения после кирки.
    Видимость и соседство считаются с первого наблюдения после её изготовления.
    У соседней клетки агент сам выбирает поворот и действие добычи.</p>"""
    out += "<h3>Что изменилось на тех же картах</h3>"+paired_table(stats, tab)
    out += """<p class="g-note">Основное сравнение — память и поиск вместе против игры без помощи.
    Выигрыш означает смену провала на успех, потеря — обратный переход. Δ шагов — медиана разности
    на картах, где оба варианта добыли железо. Интервалы получены парным бутстрэпом по картам
    (10 000 выборок), p — двусторонний точный тест Мак-Немара без поправки на множественные сравнения.
    Сиды обучения анализируются отдельно, 60 карт не удваиваются. Бутстрэп и точный тест используют
    разные методы. При малом числе изменившихся исходов их выводы могут расходиться.
    Если исходы полностью совпадают, бутстрэп даёт нулевой разброс только в этой выборке.</p>"""
    for m in job.MODELS:
        d = stats[m]["search_control"]
        out += (f'<p><b>Сид {m[-1]}.</b> На {len(d["gain_from_unseen"])} выигранных картах контроль '
                f'не видел руду после кирки, ещё на {len(d["gain_from_seen"])} видел её, но не добыл. '
                f'Потеряно ранее успешных карт — {d["a_only"]}.</p>')
    out += examples(groups, tab)
    records = {k:dict(short=k[-2:], **{m:groups[m][k] for m in job.MODELS}) for k in groups[job.MODELS[0]]}
    out += "<h3>Шаги до добычи на картах, где справились все три варианта</h3>"
    out += '<div class="g-plots">'+''.join(previous.paired_steps(records,m,image,short_ids=True) for m in job.MODELS)+'</div>'
    out += per_map(groups,tab,details)
    out += details("Как воспроизвели и проверили эксперимент",f"""<p>Использовали два последних чекпойнта
        GRPO с наградой 0/1 и скоростью обучения 10⁻⁶. Проверили контрольные суммы весов и кода.
        Условия включают student-v3, температуру 1, лимит 500 шагов и отдельный генератор на эпизод.
        Все эпизоды начинались с нуля на CPU. До первого различия в действиях варианты вычисляли общую
        траекторию. При расхождении копировали состояние среды, памяти и генератора. Даже при замене
        движения контроллером модель генерировала ответ.</p>
        <p>Контроллер видит локальное наблюдение и предыдущее действие. Он совмещает освещённые части
        двух соседних обзоров, а при неоднозначном сдвиге сбрасывает карту. Абсолютных координат
        и сигналов об успешности перемещения он не получает. Повторно проиграли по отдельности все
        {checked} траекторий по записанным действиям и проверили шаги достижений, видимости руды,
        соседства, завершения и навигационные замены.</p>
        <p>Код лежит в <code>scripts/grpo_spatial60.py</code>, <code>scripts/check_grpo_spatial60.py</code> и
        <code>scripts/grpo_spatial60_report.py</code>. Данные по картам — в
        <a href="runs/grpo_spatial60/maps.csv">maps.csv</a>.</p>""")
    return out


def finish():
    groups = collect()
    panels = summarize(groups)
    pairs = [panels[m]["search_control"] for m in job.MODELS]
    same = {k:sorted(set(pairs[0][k]) & set(pairs[1][k])) for k in ("gains","losses")}
    replayed = replay_count(groups)
    export_maps(groups)
    job.ref.save(job.OUT / "summary.json",dict(plan=job.ref.sha(job.PLAN), models=panels, both=same,
                                             replayed=replayed))
    print(panels, same)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--progress", action="store_true")
    progress() if ap.parse_args().progress else finish()
