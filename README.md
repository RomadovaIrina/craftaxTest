# Craftax · адаптивная токенизация и обучение с подкреплением

[Скачать HTML-отчёт](https://github.com/RomadovaIrina/craftaxTest/raw/refs/heads/main/report.html) · [Результаты по эпизодам](results/episodes.csv) · [Датасет](https://huggingface.co/datasets/RomadovaIrina/cl-at-craftax) · [Веса](https://huggingface.co/RomadovaIrina/cl-at-craftax) · [Логи](https://huggingface.co/RomadovaIrina/cl-at-craftax/tree/main/logs)

Откройте скачанный `report.html` в браузере. Графики, таблицы и интерактивный разбор карт встроены. Доступ к двум репозиториям Hugging Face выдаётся отдельно.

## Что проверяли

Помогает ли обучаемая сегментация текста агенту, который на каждом ходу читает локальное наблюдение и генерирует рассуждение и действие? Все три модели обучены с нуля на одном корпусе. У GPT-2 фиксированный BPE, у H-Net сегментация по байтам с обучаемыми границами, у гибрида внутри H-Net стоит GPT-2.

**Основная серия** использует один сид обучения, 100 общих карт и последнюю версию весов после PPO. В каждой из пяти задач 20 карт. Успех означает выполнение назначенной цели до завершения эпизода.

| Политика | Все карты | Стол | Деревянная кирка | Камень | Каменная кирка | Железо |
|---|---:|---:|---:|---:|---:|---:|
| GPT-2 после SFT | 78 | 19 | 20 | 16 | 11 | 12 |
| GPT-2 + PPO · R2 last | 87 | 19 | 19 | 18 | 16 | 15 |
| Гибрид после SFT | 74 | 20 | 20 | 16 | 11 | 7 |
| Гибрид + PPO · R1 last | 78 | 20 | 19 | 16 | 14 | 9 |
| Гибрид + PPO и ratio loss · R3 last | 75 | 20 | 19 | 16 | 15 | 5 |
| H-Net после SFT | 71 | 19 | 18 | 17 | 13 | 4 |

Наибольший прирост в основной серии у GPT-2 (+9 карт). При выборе чекпойнта R2 по 25 dev-картам получилось 72/100. Два отдельных повтора проектного PPO дали 67 и 80 из 100 на последних весах. Одного удачного запуска недостаточно, чтобы утверждать, что PPO стабильно улучшает результат. При этом бюджете гибрид не превзошёл GPT-2.

В отчёте отдельно разобраны Qwen v4, контроль с компонентами CleanRL, GRPO, пространственная память, MemUP и активный поиск. При одинаковой навигации без координат на 60 картах с железом GPT-2 до GRPO решил 31, после GRPO — 35 и 34. Оба парных интервала разницы включают ноль.

## Проверка отчёта без GPU

```bash
python -m pip install matplotlib
python scripts/build_review_report.py
```

Скрипт пересобирает основной отчёт из [агрегатов](results/analysis.json) и [730 поэпизодных записей](results/episodes.csv). Он сверяет сиды, успехи по целям и достижения. Дополнительные главы GRPO включены как зафиксированный HTML-фрагмент, построенный по исходным архивам. [Поэпизодные результаты на железе](results/grpo_sft60.csv) содержат 60 карт × 3 модели × 3 режима. Полные траектории учителя и бинарные веса хранятся отдельно.

## Подготовка окружения

Linux x86-64 с NVIDIA, Python 3.11, PyTorch 2.6.0 + CUDA 12.6. JAX считает среду на CPU. Обучение языковых моделей использует CUDA. Для официального H-Net нужны Mamba2, FlashAttention и causal-conv1d. Коммиты [Craftax](https://github.com/MichaelTMatthews/Craftax/tree/d8499d3da008f21c8b67404aae72551c9b1d636a), [H-Net](https://github.com/goombalab/hnet/tree/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2) и BALROG закреплены в [установщике](scripts/setup_server.sh).

```bash
bash scripts/setup_server.sh
source .venv/bin/activate
export CLAT_STUDENT_PROMPT=student-v3 JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python scripts/preflight_gpu.py
```

## Данные и оценка учителя

Учитель `openai/gpt-oss-20b`, MXFP4, [шаблон v7](prompts/balrog-style-craftax-adaptation-v7.txt). Для полного Craftax использована англоязычная адаптация шаблона BALROG Crafter. Наблюдение содержит поле 9×11, видимые ресурсы, инвентарь, HUD и подсказки, вычисляемые из наблюдения. История выключена. У учителя грамматика задаёт теги и допустимые имена действий. Студенты генерируют свободно. При ошибке разбора выполняется NOOP.

30 карт zero-shot совпадают с подмножеством `core30` финальной сотни. Они исключены из 1 000 демонстраций. В датасете по 200 эпизодов на цель. Обучение использует 800 эпизодов (69 609 шагов), валидация 100 (9 895), тест 100 (7 213). Автоматическая разметка 200 шагов стратифицирована по цели и исходу. Она оценивает согласованность текста с наблюдением и действием. [Критерии](docs/audit_rubric.md) · [Разметка](https://huggingface.co/datasets/RomadovaIrina/cl-at-craftax/tree/main/audit).

### Восстановить опубликованные демонстрации

После входа в HF с доступом на чтение из корня проекта выполните команды ниже. Каталог для восстановления должен быть новым.

```bash
hf download RomadovaIrina/cl-at-craftax --repo-type dataset --local-dir data/release
python scripts/restore_teacher.py data/release --out data/teacher/dataset
python scripts/dataset_stats.py --store data/teacher/dataset --out runs/reproduce/dataset.json
cp -r data/release/audit runs/reproduce/audit_check
python scripts/audit.py summary --dir runs/reproduce/audit_check
```

### Повторить сбор с нуля

Для нового сбора используйте отдельную рабочую копию без восстановленных эпизодов. Нужен `llama-server` из llama.cpp b12977 и [GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/41e8a94d15d62070b36cf4553a0250717ecf46b8). Параметры запроса, грамматика и манифесты находятся в [конфигурациях](configs/submission). Декодирование стохастическое, повторный сбор может дать другие траектории.

```bash
llama-server --host 127.0.0.1 --port 8015 --alias openai/gpt-oss-20b --jinja --skip-chat-parsing \
  -m gpt-oss-20b-MXFP4.gguf -ngl all --parallel 8 --ctx-size 32768 --flash-attn on --reasoning-budget 0
```

В другом терминале с тем же окружением запустите сбор. После него освободите GPU от сервера учителя.

```bash
python scripts/collect.py --config configs/submission/collect_zeroshot.json --workers 8 --warmup-first
python scripts/dataset_stats.py --store data/teacher/zeroshot --out runs/reproduce/zeroshot.json
python scripts/collect.py --config configs/submission/collect_dataset.json --workers 8 --order balanced
python scripts/dataset_stats.py --store data/teacher/dataset --out runs/reproduce/dataset.json
python scripts/audit.py sample --store data/teacher/dataset --n 200 --out runs/reproduce/audit
```

## Обучение и оценка

[Основные конфигурации](configs/submission) воспроизводят параметры запусков с относительными путями. Все модели проходят 10 эпох. Для PPO берём лучшие по валидации SFT-веса. R1 и R3 используют одну и ту же исходную политику и инициализацию критика. Одна итерация завершается после 20 целых эпизодов, поэтому при целевом бюджете 60 000 фактически получились 61 727, 60 713 и 61 877 шагов для R1, R2 и R3 соответственно.

```bash
bash scripts/reproduce_main.sh
```

В [скрипте](scripts/reproduce_main.sh) приведены отдельные команды для SFT, PPO и оценки. Порядок запуска не влияет на разделение данных. Действие политики — вся последовательность ответа. Награда задаётся средой плюс единица за цель. Эпизод заканчивается при успехе, завершении среды или через 500 шагов. Для R3 добавлен штраф за отклонение от целевого сжатия 4:1 с коэффициентом 0,03. Исходный R3 продолжался на другой GPU в IEEE FP32 после расхождения вероятностей. В скрипте этот режим включён для всего обучения R3. Побитовая идентичность между разными GPU не гарантирована.

### Оценить опубликованные веса без обучения

```bash
hf download RomadovaIrina/cl-at-craftax --repo-type model --local-dir data/models
python scripts/evaluate.py --ckpt data/models/pretrain/gpt2/best.pt --config configs/eval_final.json --out runs/check/gpt2
python scripts/evaluate.py --ckpt data/models/ppo/r1/last.pt --config configs/eval_final.json --out runs/check/r1
python scripts/evaluate.py --ckpt data/models/ppo/r3/last.pt --config configs/eval_final.json --out runs/check/r3
python scripts/replay_navigation.py --weights data/models
```

Последняя команда использует CPU и повторяет 540 эпизодов с проверкой действий через независимое воспроизведение. Для короткой проверки добавьте `--limit 1 --model sft`. Переключение на навигацию допустимо только после изготовления каменной кирки. Вход контроллера ограничен наблюдениями и прошлым действием. В раннем опыте с координатами была привилегированная информация, он вынесен отдельно.

### Сохранность чекпойнтов

- [17 наборов весов и их хеши](results/checkpoints.json) содержат параметры модели и токенизатор для оценки. Состояние оптимизатора не включено.
- Веса SFT гибрида восстановлены из состояния R3 до первого обновления. Хеш политики `fb1017ac29cc5d07` совпал с записями инициализации R1 и R3. Для R3 оценён last. Полная оценка best была остановлена.
- Для первоначального GPT-2 R2 доступны [журнал](https://huggingface.co/RomadovaIrina/cl-at-craftax/tree/main/logs/ppo/r2), [оценка last](https://huggingface.co/RomadovaIrina/cl-at-craftax/tree/main/eval/r2_last) и [оценка best](https://huggingface.co/RomadovaIrina/cl-at-craftax/tree/main/eval/r2_best). Файлы весов этого запуска не восстановлены. [Веса повторных запусков](https://huggingface.co/RomadovaIrina/cl-at-craftax/tree/main/replication) относятся к другим измерениям.

## Дополнительные сравнения

Основной [PPO](src/clat/ppo.py) реализован в проекте. В независимом контроле использованы [компоненты CleanRL](src/clat/cleanrl_ppo.py) с [лицензией MIT](src/clat/CLEANRL_LICENSE). Две реализации используют общий сбор текстовых ответов. [GRPO](src/clat/grpo.py) адаптирован из [verl](src/clat/verl_grpo.py), [лицензия Apache 2.0](src/clat/VERL_LICENSE). Четыре попытки на одной карте различаются сидом генерации. Для выбранной настройки сигнал группы равен успеху по назначенной цели, LR 1e-6.

```bash
mkdir -p runs/v8
cp data/models/pretrain/gpt2/best.pt runs/v8/gpt2.pt
for seed in 0 1; do
  python scripts/train_ppo.py --config configs/ppo_r2_cleanrl.json --seed "$seed" --set name=r2_gpt2_clat_control ppo.update_rule=clat
  python scripts/train_ppo.py --config configs/ppo_r2_cleanrl.json --seed "$seed"
  bash run_grpo_goal.sh slow "$seed"
done
```

[Протокол GRPO](docs/grpo_craftax.md) · [Навигация](docs/grpo_spatial60.md) · [Реализация активного поиска](scripts/relative_switch.py) · [Обучаемая память](src/clat/memup.py). Скрипты с прежними именами запусков используют архивы соответствующих серий. Для основной серии используйте `configs/submission`, для сравнения памяти на опубликованных весах — `scripts/replay_navigation.py`.
