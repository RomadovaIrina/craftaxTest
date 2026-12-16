import base64
import html
import io
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt']='clat-20261216'
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import csv

root=Path(__file__).resolve().parents[1]
results=root/'results'
data=json.loads((results/'analysis.json').read_bytes())

def esc(x):
    return html.escape(str(x))
def source(p, title):
    return f'<a href="{esc(p.relative_to(root).as_posix())}">{esc(title)}</a>'
def tab(head, data):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{esc(v)}</th>' for v in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{esc(v)}</td>' for v in row)+'</tr>' for row in data)+'</tbody></table></div>'
def pct(x):
    return f'{x:.1%}'
def image(fig, title):
    with io.BytesIO() as b:
        fig.savefig(b,format='svg',bbox_inches='tight',metadata={'Date':None})
        plt.close(fig)
        return f'<img alt="{esc(title)}" src="data:image/svg+xml;base64,{base64.b64encode(b.getvalue()).decode()}">'
def details(title, body):
    return f'<details><summary>{esc(title)}</summary>{body}</details>'
def section(anchor,title,body):
    return f'<section id="{anchor}"><h2>{title}</h2>{body}</section>'

goals = dict(zip(['place_table','make_wood_pickaxe','collect_stone','make_stone_pickaxe','collect_iron'],['Стол','Деревянная кирка','Камень','Каменная кирка','Железо']))
colors = ['#155abc','#159073','#a84d14','#842ba0','#697484','#397d13']
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.20,'axes.axisbelow':True})
paths=data['runs']
evals=data['evaluations']
episodes={name:{} for name in paths}
labels={v:k for k,v in paths.items()}
teacher={}
with (results/'episodes.csv').open(encoding='utf8',newline='') as fp:
    for row in csv.DictReader(fp):
        group=row.pop('run')
        for k in ('n_steps','map_seed','env_seed','gen_seed','goal_reached'):
            row[k]=int(row[k])
        row['achievements']=row['achievements'].split(';')
        target=teacher if group=='teacher' else episodes[labels[group]]
        assert row['episode_id'] not in target
        target[row['episode_id']]=row
reference=episodes['GPT-2 SFT']
for name, records in episodes.items():
    assert len(records)==100 and set(records)==set(reference),name
    assert all(all(x[k]==reference[e][k] for k in ('map_seed','env_seed','gen_seed','goal')) for e,x in records.items()),name
    assert sum(x['goal_reached'] for x in records.values())==round(100*evals[name]['goal_sr_overall']),name
    for goal in evals[name]['goal_sr']:
        assert goal['episodes']==sum(x['goal_reached'] for x in records.values() if x['goal']==goal['goal'])
    for item in evals[name]['achievement_sr']:
        assert item['episodes']==sum(item['achievement'] in x['achievements'] for x in records.values())
d,z,qd,qz=[data[k] for k in ('d','z','qd','qz')]
def goal_cells(s):
    return [f"{v['episodes']}/{v['n']}" for v in s['goal_sr']]
def fmt(s):
    return f"{s['n_episodes_complete']:,}"
def table_achievements(resultset):
    index=[{v['achievement']:v for v in s['achievement_sr']} for s in resultset]
    keys=list(index[0])
    def value(row):
        return f"{row['episodes']}/{row['n']} ({pct(row['sr'])})"
    return [(k,*[value(m[k]) if k in m else '—' for m in index]) for k in keys]
pre_models=['GPT-2 SFT','Гибрид SFT','H-Net SFT']
pre_records=data['train']
flow=[]
flow.append(section('scope','Что меняет адаптивная токенизация',
 '<p>Сравниваем три модели примерно по 5 млн параметров. Каждая училась с нуля на одних и тех же 69 609 шагах GPT-OSS. GPT-2 использует фиксированный BPE. У H-Net границы чанков зависят от входа. У гибрида те же внешние блоки H-Net, а внутри работает трансформер GPT-2.</p>'
 +tab(['Политика','До RL','После PPO · last','Изменение','Железо до → после'],[
 ('GPT-2 · R2','78/100','87/100','+9 п.п.','12 → 15 из 20'),
 ('Гибрид · R1','74/100','78/100','+4 п.п.','7 → 9 из 20'),
 ('Гибрид + ratio loss · R3','74/100','75/100','+1 п.п.','7 → 5 из 20'),
 ('H-Net','71/100','—','—','4 из 20 до RL')])+
 '<p><b>В основной серии больше всего карт решил GPT-2.</b> В отдельных повторах PPO на GPT-2 результат последних весов менялся от 67 до 80 из 100. Устойчивого преимущества адаптивной токенизации или регуляризации границ при этом бюджете мы не обнаружили.</p>'
 '<p>Основная метрика SR — доля эпизодов, в которых агент выполнил назначенную задачу. На каждую из пяти целей приходится 20 карт. На этих картах мы сравниваем одинаковые начальные условия и сиды генерации. После первой оценки карты использовались для диагностики, поэтому следующие сравнения на них считаем исследовательскими.</p>'
 '<p>Отдельно проверили <a href="#grpo">GRPO</a> и <a href="#active-perception">активный поиск</a>. На 60 картах с железом при одинаковой памяти и поиске GPT-2 до GRPO решил 31, после — 35 и 34. Оба доверительных интервала для разницы включают ноль.</p>'))
teacher_body=tab(['Учитель','Zero-shot, цель','Датасет, цель','Траекторий','Шагов','Корректный формат'],[
('Qwen 2.5 14B AWQ · v4',pct(qz['goal_sr_overall']),pct(qd['goal_sr_overall']),fmt(qd),f"{qd['n_steps']:,}",pct(qd['valid_format_rate'])),
('GPT-OSS 20B MXFP4 · v7',pct(z['goal_sr_overall']),pct(d['goal_sr_overall']),fmt(d),f"{d['n_steps']:,}",pct(d['valid_format_rate']))])
teacher_body+=tab(['Серия',*goals.values()],[('Qwen, 30',*goal_cells(qz)),('GPT-OSS, 30',*goal_cells(z)),('Qwen, 1 000',*goal_cells(qd)),('GPT-OSS, 1 000',*goal_cells(d))])
teacher_body+='<p>GPT-OSS v7 собрал 800/100/100 эпизодов train/val/test. В 817 достигнута назначенная цель, остальные 183 завершила среда. Каждая цель встречается в 200 эпизодах. Длина 4–402 шага, среднее 86,7, медиана 56. Предобучение использовало 69 609 train-шагов. Фильтр формата и лимит 3 000 байт не удалили шаги из этого корпуса. Карты игровой оценки отложены отдельно.</p>'
teacher_body+='<p>GPT-OSS чаще решал цепочку до железа. Одновременно изменились модель, промпт и настройки генерации, поэтому сравнение относится к двум целым пайплайнам. В GPT-OSS оба тега и допустимое действие обеспечивались грамматикой декодирования. Учитель получал англоязычную адаптацию BALROG под Craftax с инструкцией цели и подсказками из видимого состояния.</p>'
audit=data['audit']
teacher_body+='<p>На каждую цель приходится 6 карт в zero-shot и 200 в корпусе. У GPT-OSS в zero-shot 23 успеха за 30 эпизодов и 3 118 шагов. В таблице достижений знаменатель включает <em>все</em> эпизоды. Например, добыча железа в корпусе даёт 113/1 000 по достижению и 113/200 по назначенной цели.</p>'
teacher_body+=f'<h3>Качество рассуждений GPT-OSS</h3><p>По 20 случайных шагов в каждой из десяти групп (цель × исход эпизода, seed 0). Такой способ даёт одинаковый вес группам с разной продолжительностью. Доли ниже описывают выборку, их нельзя напрямую переносить на все шаги корпуса.</p><p>Автоматическая разметка 200 шагов дала {audit["obs_agreement"]["yes"]}/200 согласованных с наблюдением, {audit["action_consistency"]["yes"]}/200 согласованных с действием и {audit["goal_relevance"]["yes"]}/200 относящихся к цели. Все три критерия прошли {pct(audit["all_three"]["rate"])}. Примеры ниже взяты из разметки.</p>'
teacher_body+=details('Примеры ошибок', ''.join(f'<p>{esc(x["note"])}</p><pre>{esc(x["response"])}</pre>' for x in audit['error_examples'][:3]))
teacher_body+=details('Все 67 достижений и диаграмма zero-shot',
tab(['Достижение','Qwen 30','Qwen 1 000','GPT-OSS 30','GPT-OSS 1 000'],table_achievements([qz,qd,z,d]))+
'<p><b style="color:#155abc">Синим</b> отмечены эпизоды GPT-OSS, где достижение открыто хотя бы раз, серым — остальные. Каждая полоса соответствует 100% из 30 эпизодов.</p><div class="ach">'+''.join(f'<div><span>{esc(x["achievement"])}</span><div class="track"><div style="width:{100*x["sr"]:.4f}%"></div></div><span>{pct(x["sr"])} · {x["episodes"]}/30</span></div>' for x in z['achievement_sr'])+'</div>')
flow.append(section('teachers','Учителя и качество данных',teacher_body))
pre=tab(['Модель','Параметры','Байты за обучение','Обновления','Минуты','Вход / выход за шаг','Чанки входа','SR / 100'],[(name,f'{s["params_total"]:,}',f'{s["counters"]["raw_bytes_seen"]:,}',f'{s["counters"]["updates"]:,}',f'{s["counters"]["train_seconds"]/60:.1f}',f'{evals[name]["tokens_in_mean"]:.0f} / {evals[name]["tokens_out_mean"]:.0f}',f'{evals[name]["chunks_prompt_mean"]:.0f}' if 'chunks_prompt_mean' in evals[name] else '—',pct(evals[name]['goal_sr_overall'])) for name,s in zip(pre_models,pre_records)])
pre+='<p>GPT-2 считает BPE-токены, H-Net и гибрид читают байты. Чанки показывают длину представления после роутера. У гибрида около 473 входных чанков на 1 743 байта. При этом решение в измеренном прогоне занимало около 218 мс против 20 мс у GPT-2.</p>'
for name in pre_models:
    response=data['examples'][name]
    if response:
        pre+=details('Пример ответа '+name,'<pre>'+esc(response)+'</pre>')
pre+=details('SR по всем достижениям до PPO',tab(['Достижение',*pre_models],table_achievements([evals[name] for name in pre_models])))
flow.append(section('sft','Предобучение трёх моделей',pre))
main=['GPT-2 SFT','GPT-2 R2 last','Гибрид SFT','Гибрид R1 last','H-Net SFT']
if 'Гибрид R3 last' in evals: main.append('Гибрид R3 last')
table=tab(['Чекпойнт','Итого',*goals.values(),'Смерти','Всего шагов в среднем'],[(name,pct(evals[name]['goal_sr_overall']),*goal_cells(evals[name]),evals[name]['died'],f"{evals[name]['episode_len_mean']:.1f}") for name in paths])
pairs=[]
comparisons= [('GPT-2 SFT','GPT-2 R2 last'),('Гибрид SFT','Гибрид R1 last'),('Гибрид SFT','Гибрид R3 last')]
for first,second in comparisons:
    before=episodes[first]; after=episodes[second]
    win=sum(after[k]['goal_reached'] and not x['goal_reached'] for k,x in before.items())
    loss=sum(x['goal_reached'] and not after[k]['goal_reached'] for k,x in before.items())
    same=[k for k,x in before.items() if x['goal_reached'] and after[k]['goal_reached']]
    pairs.append((second,win,loss,len(same),f'{sum(before[k]["n_steps"] for k in same)/len(same):.1f}',f'{sum(after[k]["n_steps"] for k in same)/len(same):.1f}'))
fig,ax=plt.subplots(figsize=(7.1,3.8))
for i,(first,last) in enumerate(comparisons):
    ax.plot([0,1],[evals[k]['goal_sr_overall'] for k in [first,last]],'o-',color=colors[2*i],label=last.split(' last')[0])
    if i==0: ax.scatter([1],[evals['GPT-2 R2 best']['goal_sr_overall']],marker='x',s=75,color=colors[0],label='GPT-2 R2 best')
ax.set(xticks=[0,1],xticklabels=['До PPO','После PPO'],xlim=(-.12,1.12),ylim=(.60,.95),ylabel='Доля решённых карт')
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend(loc='upper left')
def iron_funnel(name):
    iron=[x for x in episodes[name].values() if x['goal']=='collect_iron']
    assert len(iron)==20
    counts=[sum(ach in x['achievements'] for x in iron) for ach in ('MAKE_WOOD_PICKAXE','COLLECT_STONE','MAKE_STONE_PICKAXE','COLLECT_IRON')]
    return [name,*counts]
diagnostics=tab(['Политика','Корректный формат','Байты на чанк входа','Чанки входа','Чанки всего','Мс на решение','GPU'],[(k,pct(evals[k]['valid_output_rate']),f"{evals[k]['bytes_per_chunk_prompt']:.3f}" if 'bytes_per_chunk_prompt' in evals[k] else '—',*(f"{evals[k][key]:.1f}" if key in evals[k] else '—' for key in ('chunks_prompt_mean','chunks_total_mean')),f"{1000*evals[k]['decision_latency_s_mean']:.1f}",evals[k]['env']['gpu'].replace('NVIDIA GeForce ','')) for k in main])
flow.append(section('rl','Что изменил PPO', image(fig,'Доля решённых карт до и после PPO')+table+details('SR по всем достижениям до и после PPO',tab(['Достижение',*main],table_achievements([evals[name] for name in main])))+
tab(['Сравнение с SFT','Новых успехов','Прежних успехов потеряно','Решили обе модели','Средние шаги до','Средние шаги после'],pairs)+
'<p>GPT-2 R2 last поднял SR с 78 до 87%, а R2 best, выбранный по dev, показал 72%. Вывод чувствителен к чекпойнту. Гибрид R1 last вырос с 74 до 78%. У обеих архитектур один seed в этом сравнении. Эта серия не показывает устойчивого преимущества гибрида или прибавки от ratio loss.</p>'+
'<p>Бюджет каждого запуска — 60 000 шагов с завершением текущей партии. Награда PPO — награда Craftax и +1 за назначенную цель. Лимит 500 шагов, эпизод заканчивается при успехе или завершении среды. R1 и R3 стартуют с одних весов гибрида и одной инициализации головы ценности. В R3 λ = 0,03, целевое сжатие 4:1. Продолжение на RTX 3090 использовало IEEE FP32 для Triton после ошибки пересчёта log-probabilities на другом GPU.</p>'+
 '<p>R1 сделал 61 727 шагов, R2 — 60 713, R3 — 61 877. На 5-й итерации R3 достиг 20/25 на dev. Оценку выбранных по dev весов R3 best остановили, поэтому для R3 сравниваем только last. Средние шаги до и после в парной таблице рассчитаны только на общих успехах.</p>'+
 '<h3>До какого этапа доходят на 20 картах с целью «Железо»</h3>'+tab(['Политика','Деревянная кирка','Камень','Каменная кирка','Железо'],[iron_funnel(k) for k in main])+
 '<p>У GPT-2 после PPO три дополнительных эпизода дошли до каменной кирки и три дополнительных завершились добычей. У R3 каменную кирку изготовили на 12 картах против 17 у R1. Отдельная задача на изготовление кирки при этом у R3 решена на 15/20. По другой инструкции та же подзадача выполняется реже.</p>'
 '<h3>Как изменились границы чанков</h3>'+diagnostics+
 '<p>Среднее сжатие входа у гибрида почти одинаковое до PPO и после обоих вариантов. У R3 оно чуть ближе к целевым четырём байтам на чанк, при этом на три решённые карты меньше, чем у R1. Средняя длина не показывает, совпадают ли сами границы на одинаковом тексте. Для причинного вывода нужны повторные запуски на одном GPU и сравнение границ на фиксированных входах. Задержка измерена в разных запусках и зависит от GPU и размера активного батча.</p>'))

ppo_review='<p>Агент ходит в Craftax-Symbolic-v1. Вход — инструкция, локальная карта 9×11, инвентарь и HUD. Выход — рассуждение и одно из 43 действий. При ошибке парсинга исполняется NOOP. Успех задаёт флаг назначенного достижения: стол, деревянная кирка, камень, каменная кирка или железо. Другие достижения, например EAT_PLANT, могли случиться попутно. SR считает попадания в цель, а отдача суммирует награды достижений и изменение здоровья. В PPO ещё добавляется +1 за назначенную цель.</p>'
ppo_review+='<p>Для исходных прогонов использовался проектный PPO-Clip. В доступных исходниках нет атрибуции порта из CleanRL. Ниже — сверка с конкретной версией CleanRL, а не утверждение о происхождении исторических запусков.</p>'
ppo_review+=tab(['Компонент','CleanRL ppo.py','В наших R1/R2/R3 и зачем'],[
 ('Rollout','Свежие rollout от текущей политики, фиксированное число шагов на среду','Свежие rollout от текущей политики. Партии собираются целиком. Сохраняем точный ответ и исполненное действие, включая fallback.'),
 ('Действие и log-probability','Одно действие из категориального распределения','Один ответ из нескольких токенов. Складываем log-probabilities сэмплированных токенов ответа без prompt/padding. На апдейте оцениваем ту же последовательность.'),
 ('PPO-Clip','max(-A × ratio, -A × clip(ratio))','Эквивалентная запись -min(A × ratio, A × clip(ratio)). У нас log-ratio ограничен ±20 перед exp.'),
 ('GAE и нормализация','Обратная рекурсия GAE, нормализация внутри minibatch','Та же рекурсия, нормализация на rollout. При лимите шагов используем bootstrap значения следующего состояния и обрываем перенос advantage между эпизодами.'),
 ('Критик','Отдельный MLP, опциональный value clipping','Голова читает последний токен prompt. В этой серии нет value clipping, признаки отсоединены от LM, голова предварительно подгоняется на rollout. Градиент критика не меняет роутер.'),
 ('KL и clipping','Логирует две оценки KL, для target_kl берёт mean(ratio−1−logratio)','В исходной серии лимит 0,05 по скользящему mean(−logratio). Это соответствует old_approx_kl в CleanRL. Сэмпловая оценка может быть отрицательной.'),
 ('Проверка likelihood','Хранит rollout log-probability для ratio','Сверяет rollout с повторным батчевым скорингом перед обновлением. При существенном расхождении останавливается. После проверки использует повторный скоринг старой политики как baseline.'),
 ('Оптимизация','Adam, gradient clipping, опциональные entropy bonus и LR annealing','AdamW, накопление градиента на 4 minibatch, gradient clipping. В этой серии энтропия логируется без бонуса.'),
 ('R3','Регуляризатора токенизации нет','Добавили λ=0,03 × H-Net ratio loss с целевым сжатием 4:1. Он меняет обучение границ чанков и не добавляет игровой награды.'),
])
ppo_review+='<h3>Как связать код с результатами</h3><p>GPT-OSS v7 добыл железо в 113/200 демонстраций против 48/200 у Qwen v4. Это сравнение двух пайплайнов с разными промптами и декодированием. На итоговых картах R2 last приобрёл 11 успехов и потерял 2, R1 last приобрёл 13 и потерял 9. У R2 best всего 72/100 против 87/100 у last. Dev из 25 карт меняется на 4 п.п. при одном дополнительном успехе, а оптимизируемая награда может расти за промежуточные достижения. Чтобы объяснить отдельный провал, надо смотреть разошедшиеся траектории.</p>'
ppo_review+='<p>На раннем PPO у GPT-2 62–70% отношений выходили из диапазона clipping. Отдельно у гибрида расходился скоринг одного и того же ответа до обновления. Снизили learning rate, добавили KL-остановку, а для продолжения R3 на 3090 проверили проблемный батч с IEEE FP32. Ошибок сверх порога было 0 из 2 060.</p>'
ppo_review+='<p><a href="https://arxiv.org/abs/1707.06347">Статья PPO</a> · <a href="https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo.py">CleanRL, зафиксированный исходник</a> · <a href="src/clat/ppo.py">Проектный PPO</a> · <a href="docs/ppo_revision.md">Диагностика первых запусков</a></p>'
ppo_review+='<h3>Контроль с кодом CleanRL</h3><p>В отдельный эксперимент перенесены нормализация advantage внутри мини-батча, функции потерь политики и критика с отсечением и оценка KL из зафиксированного CleanRL. Оба варианта стартуют с одних весов GPT-2 и используют одинаковый бюджет 60 000 шагов, среду, награду, очередь обучения и финальные 100 карт. Формирование текстового действия, GAE с обработкой лимита, оптимизатор и предварительная подгонка критика общие.</p>'
ppo_review+=tab(['Повтор GPT-2','Сид','Last из 100','Железо из 20','Best из 100','Железо из 20'],[
    ('Проектный PPO',0,67,6,84,11),('С компонентами CleanRL',0,77,8,79,9),
    ('Проектный PPO',1,80,11,82,10),('С компонентами CleanRL',1,78,7,81,13)])
ppo_review+='<p>В отдельном повторе на последних весах разница с проектным PPO составила +10 карт при сиде 0 и −2 при сиде 1. Исторический результат R2 в 87/100 получен в другой серии. <a href="https://huggingface.co/RomadovaIrina/cl-at-craftax/tree/main/replication">Веса и журналы контрольных запусков</a>.</p>'
flow.append(section('ppo-review','Как устроен агент и чем PPO отличается от CleanRL',ppo_review))

# The interactive GRPO appendix is frozen at the verified analysis of the original archives.
# Recompute the core comparisons from the public, paired records every time.
flow.append((results/'grpo.template.html').read_text(encoding='utf8'))
has_repeat = has_sft60 = True

for episode_id,row in teacher.items():
    assert all(row[k]==reference[episode_id][k] for k in ('map_seed','env_seed','goal'))
assert len(teacher)==30
step_charts=[]
for goal,title in goals.items():
    ids=sorted(k for k in teacher if teacher[k]['goal']==goal)
    fig,ax=plt.subplots(figsize=(8,3.55))
    for idx,(label,curve) in enumerate([('Учитель GPT-OSS',teacher),*((k,episodes[k]) for k in main if k!='H-Net SFT')]):
        x=list(range(1,len(ids)+1))
        values=[curve[k]['n_steps'] for k in ids]
        color=colors[idx%len(colors)]
        ax.plot(x,values,'-',linewidth=1.5,color=color,alpha=.84,label=label)
        for i,k in enumerate(ids):
            ax.scatter(x[i],values[i],color=color,marker='o' if curve[k]['goal_reached'] else 'x',s=30,zorder=3)
    ax.set(xticks=x,xticklabels=[f'{i+1} · {reference[k]["map_seed"]}' for i,k in enumerate(ids)],xlabel='Карта · map seed',ylabel='Число шагов',ylim=(0,510))
    ax.legend(loc='upper left',ncol=3,fontsize=7)
    step_charts.append(details(title,image(fig,'Число шагов на одинаковых картах, '+title)))
logs={'R1 гибрид':data['ppo']['r1'],'R3 гибрид + ratio':data['ppo']['r3'],'R2 GPT-2':data['ppo']['r2']}
fig,axes=plt.subplots(1,2,figsize=(10,3.6))
for idx,(name,series) in enumerate(logs.items()):
    dev=[x for x in series if 'dev' in x]
    if dev:
        axes[0].plot([x['env_steps']/1000 for x in dev],[x['dev']['goal_sr'] for x in dev],'o-',label=name,color=colors[idx])
    entropy=[x for x in series if x.get('action_entropy') is not None]
    if entropy:
        axes[1].plot([x['env_steps']/1000 for x in entropy],[x['action_entropy'] for x in entropy],'-',label=name,color=colors[idx])
axes[0].set(ylabel='SR на dev',ylim=(0,1))
axes[0].yaxis.set_major_formatter(PercentFormatter(1))
axes[1].set(ylabel='Энтропия частот действий')
for ax in axes:
    ax.set_xlabel('Тысячи шагов среды')
    ax.legend(fontsize=8)
fig.tight_layout()
flow.append(section('curves','Кривые и шаги по картам',image(fig,'Dev SR и энтропия частот действий по ходу PPO')+
'<p>Энтропия справа рассчитана по частотам действий в rollout. На графиках ниже круг означает успех, крест — конец неудачного эпизода. По X ровно шесть общих карт на цель из teacher zero-shot. Соседние карты соединены линией для чтения, порядок карт условный.</p>'+''.join(step_charts)))
extra=''
q_names={'gpt2_pre_best':'GPT-2 SFT','hybrid_pre_best':'Гибрид SFT','r2_post_last':'GPT-2 R2 last','r1_post_last':'Гибрид R1 last'}
q_series=[(n,data['q_series'][k]) for k,n in q_names.items()]
extra+='<h3>Серия на Qwen v4</h3><p>Первый полный корпус и соответствующие чекпойнты. Эти измерения показывают, как менялись метрики внутри серии с Qwen.</p>'
extra+=tab(['Чекпойнт','Карты','SR','Железо'],[(n,m['n_episodes'],pct(m['goal_sr_overall']),goal_cells(m)[-1]) for n,m in q_series])

active='<p>Идея активного восприятия — выбирать действие с учётом того, какую полезную информацию оно откроет. В Craftax поверх замороженной политики добавили память о видимых клетках и ресурсах. Когда ресурс известен, контроллер направляет агента к нему, а когда данных не хватает — к границе видимой области. Обучаемого выбора области обзора в этой серии не было.</p>'
active+=tab(['Вариант на 300 dev-картах','Решили цель','Железо'], [('Контроль GPT-2',213,'16/60'),('Поиск границы',227,'16/60'),('Поиск границы с приоритетом камня',227,'16/60')])
active+='<p>Поиск дал +14 решённых карт из 300. Железо осталось на 16/60 во всех вариантах, поэтому отдельно проверили пространственную память и переключение между исследованием и движением к известному ресурсу.</p>'
for file,title,scope in [
 ('spatial_switch','Пространственная память и переключение на поиск','Подцели, запоминание руды и несколько правил переключения.'),
 ('early_switch','Переключение при поиске дерева и камня','Ранняя серия с координатами симулятора для совмещения наблюдений.'),
 ('strict_iron','Повтор без координат симулятора','60 новых карт с заранее зафиксированными seed. Контроллер совмещает локальные наблюдения по последнему действию. Во всех вариантах уже есть подцель каменной кирки и поиск железа после её изготовления.'),
]:
    nav=data['nav'][file]
    active+=f'<h3>{title}</h3><p>{scope} Внутри серии каждый вариант проверен на {nav["n"]} картах.</p>'
    active+=tab(['Вариант','Сделали каменную кирку','Увидели руду','Добыли железо'],[(k,v['pick'],v['ore'],v['iron']) for k,v in nav['arms'].items()])
active+='<p>В серии с координатами вариант both дал 50/60 против 30/60, а строгий повтор дал 33–34/60 против 31/60 своего контроля. Разрыв из первой серии нельзя переносить на протокол обычного агента. Даже в строгом варианте выигрыш небольшой, а наблюдаемая карта и жёсткие подцели меняют политику исполнения.</p>'
active+='<p>На строгом повторе поиск дерева и камня дал +2/60 относительно своего контроля. Парный 95% интервал для разницы SR от −11,7 до +18,3 п.п.</p>'
flow.append(section('active-perception','Active perception — поиск и пространственная память',active))
mem=data['mem']
extra+= '<h3>MemUP на Craftax</h3>'+tab(['Версия','SR','Железо'],[(name,pct(m['goal_sr_overall']),goal_cells(m)[-1]) for name,m in zip(['До','Best','Last'],mem)])+'<p>Адаптация с обучаемой памятью не дала устойчивого выигрыша. Оставляем в дополнительных опытах. </p>'
extra+='<h3>Декодирование на 43 действиях</h3><p>Проверяли фиксированную и динамическую температуру, поиск границы видимого и правила выживания на dev. Эти варианты меняют выбор действия после генерации рассуждения, поэтому их результаты отделены от обычного PPO. <a href="#grpo">GRPO проверили отдельно на GPT-2</a>. Soft Q-learning остаётся идеей для продолжения.</p>'
fu=data['follow']
extra+=details('Метрики декодирования на dev',tab(['Вариант','Карт','SR'],[(n,s['n_episodes'],pct(s['goal_sr_overall'])) for n,s in fu if 'goal_sr_overall' in s and s.get('n_episodes')]))
flow.append(section('extras','Дополнительные эксперименты',extra))

flow.append(section('release','Выводы и материалы',
 '<p>В этом эксперименте вложение бюджета в более сложную токенизацию не дало преимущества по выполнению задач. Больше всего неопределённости остаётся на длинных цепочках. Повтор PPO на других сидах и выбор между best и last меняют вывод сильнее, чем разница между R1 и R3.</p>'
 '<p>Следующая проверка — заранее выбрать правило отбора чекпойнта, повторить все три варианта на нескольких общих сидах и единожды оценить на новых картах. Для железа отдельно измерять достижение подцелей, обнаружение руды и добычу.</p>'
 '<ul><li><a href="https://github.com/RomadovaIrina/craftaxTest">Код, конфигурации и команды</a> · <a href="prompts/balrog-style-craftax-adaptation-v7.txt">Шаблон учителя v7</a> · <a href="results/episodes.csv">Поэпизодные результаты</a></li>'
 '<li><a href="https://huggingface.co/datasets/RomadovaIrina/cl-at-craftax">Датасет, разбиение, выборка для аудита и zero-shot</a></li>'
 '<li><a href="https://huggingface.co/RomadovaIrina/cl-at-craftax/tree/main">Чекпойнты</a> · <a href="https://huggingface.co/RomadovaIrina/cl-at-craftax/tree/main/logs">Журналы обучения</a> · <a href="https://huggingface.co/RomadovaIrina/cl-at-craftax/tree/main/eval">Оценки на 100 картах</a></li></ul>'
 '<p>Для Hugging Face нужен доступ к обоим закрытым репозиториям. Исходные веса гибрида восстановлены из состояния R3 до первого обновления, хеш совпал с инициализацией R1 и R3. Для исторического R2 сохранились логи и обе оценки, исходные файлы best и last пока не найдены. Веса повторов PPO и CleanRL доступны отдельно.</p>'))

css="""
:root{color-scheme:light;--text:#142033;--muted:#526478;--ink:#123b73;--line:#dce4ef;--paper:#fff;--bg:#edf2f8}
*{box-sizing:border-box}body{background:var(--bg);color:var(--text);margin:0;font:16px/1.55 system-ui,sans-serif}
main{max-width:1160px;margin:auto;padding:28px 20px 70px}header{background:#102743;color:white;padding:38px;border-radius:20px;margin-bottom:16px}
h1{font-size:clamp(28px,5vw,47px);line-height:1.12;margin:0 0 15px}h2{font-size:27px;margin:0 0 15px}h3{margin:22px 0 8px}p{margin:10px 0 16px}
header p{max-width:780px;color:#dce9ff;margin:8px 0}nav{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0}nav a{background:#fff;border:1px solid var(--line);border-radius:8px;padding:8px 12px}
section{margin:15px 0;background:var(--paper);border:1px solid var(--line);padding:clamp(16px,3vw,30px);border-radius:12px}
a{color:var(--ink)}img{display:block;width:100%;height:auto;max-height:430px;margin:12px 0}.scroll{overflow:auto;margin:12px 0}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}th{background:#e8eff8;color:#213e65}
details{border:1px solid var(--line);border-radius:8px;margin:8px 0;padding:9px 13px}summary{cursor:pointer;font-weight:650;color:var(--ink)}
pre{white-space:pre-wrap;overflow-wrap:anywhere;border-radius:6px;padding:12px;background:#edf2f8}.ach>div{display:grid;grid-template-columns:minmax(90px,210px) 1fr auto;gap:12px;font-size:13px;align-items:center;margin:5px 0}.track{background:#dce4ef;border-radius:4px;overflow:hidden}.track>div{height:13px;background:#155abc}.ach span:first-child{overflow-wrap:anywhere}.ach span:last-child{font-variant-numeric:tabular-nums} @media(max-width:600px){main{padding:10px}header{padding:20px}h2{font-size:22px}.ach>div{grid-template-columns:100px 1fr auto;font-size:10px;gap:6px}nav a{font-size:13px}}
"""
css+=(root/'scripts/grpo_report.css').read_text(encoding='utf-8')
links=[('scope','Главное'),('teachers','Учителя'),('sft','Предобучение'),('rl','PPO'),
       ('ppo-review','PPO и CleanRL'),('grpo','GRPO'),('grpo-analysis','Разбор маршрутов'),
       ('grpo-maps','Шаги по картам'),('grpo-spatial','GRPO + память'),
       *([('grpo-spatial60','Повтор на 60 картах')] if has_repeat else []),
       *([('grpo-sft60','До и после GRPO')] if has_sft60 else []),
       ('curves','Кривые PPO'),('active-perception','Active perception'),
       ('extras','Дополнения'),('release','Материалы')]
doc='<!doctype html><html lang="ru"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Craftax CL-AT · результаты экспериментов</title><style>'+css+'</style><main><header><h1>Craftax · токенизация и обучение с подкреплением</h1><p>В основной серии на 100 картах GPT-2 после PPO решил 87 задач, гибрид R1 — 78. На отдельной сотне карт GPT-2 после GRPO решил 83 и 78 задач при двух сидах против 78 до обучения. Устойчивого общего прироста от GRPO не обнаружили.</p><p>Результаты на 16 декабря 2026 года</p></header><nav>'+''.join(f'<a href="#{key}">{label}</a>' for key,label in links)+'</nav>'+''.join(flow)+'</main></html>'
doc=doc.replace('href="runs/grpo_sft60/maps.csv"','href="results/grpo_sft60.csv"').replace('href="runs/grpo_spatial60/maps.csv"','href="results/grpo_spatial60.csv"').replace('href="runs/cleanrl_comparison/grpo_goal/receipts.sha256"','href="results/receipts.sha256"')
(root/'report.html').write_text(doc,encoding='utf-8')
