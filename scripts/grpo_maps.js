// Evaluated trajectories only. No network resources or browser storage.
(() => {
  const el = key => document.getElementById("g-" + key);
  const data = JSON.parse(el("data").textContent);
  const labels = ["SFT", "GRPO · сид 0", "GRPO · сид 1"];
  const colors = ["#657388", "#155abc", "#007f68"];
  const split = el("split"), goal = el("goal"), map = el("map"), chart = el("steps");
  const rows = () => data[split.value][goal.value];
  const narrow = window.matchMedia("(max-width: 760px)");
  const dash = ["5 4", "", "9 3 2 3"];
  const status = r => r.won ? "Успех" : r.end === "env" ? "Гибель" : "Лимит";
  function draw() {
    const points = rows(), selected = Number(map.value);
    const maxSteps = Math.max(...points.flatMap(p => p.runs.map(r => r.steps)));
    const tick = [5,10,15,20,25,30,40,50,60,80,100].find(t => 5*t >= maxSteps) || 100;
    const small = narrow.matches;
    const width = small ? 425 : 960;
    const gap = (width-86)/19;
    const x = i => 62 + i * gap;
    chart.setAttribute("viewBox",`0 0 ${width} 302`);
    const y = steps => 253 - steps / (5*tick) * 217;
    el("keys").innerHTML = labels.map((name,j) => {
      const sr = points.filter(p => p.runs[j].won).length;
      return `<span style="--arm:${colors[j]}">${name} · ${sr}/20</span>`;
    }).join("");
    let svg = `<g font-family="system-ui,sans-serif" fill="#435976" font-size="${small?15:13}"><text x="10" y="16" font-weight="600">Число шагов</text>`;
    for (let i=0; i<=5; i++) {
      const s = i*tick, h = y(s);
      svg += `<path d="M47 ${h}H${width-5}" stroke="#d7e1ef"/><text x="37" y="${h+4}" text-anchor="end">${s}</text>`;
    }
    svg += `<rect x="${x(selected)-gap*.43}" y="25" width="${gap*.86}" height="253" rx="6" fill="#155abc" opacity=".10"/>`;
    for (const [j, color] of colors.entries()) {
      const coords = points.map((p,i) => [x(i),y(p.runs[j].steps)]);
      svg += `<polyline points="${coords.join(" ")}" fill="none" stroke="${color}" stroke-width="2.2" stroke-linejoin="round" stroke-dasharray="${dash[j]}"/>`;
      coords.forEach(([cx,cy],i) => {
        const r = points[i].runs[j], rad = 6-j*1.35;
        svg += r.won ? `<circle cx="${cx}" cy="${cy}" r="${rad}" stroke="${color}" fill="white" stroke-width="2.3"/>`
          : `<path d="M${cx-5},${cy-5}l10,10m-10,0l10,-10" stroke="${color}" stroke-width="2.4"/>`;
      });
    }
    points.forEach((p,i) => {
      const tip = p.runs.map((r,j) => `${labels[j]} · ${r.steps} · ${status(r)}`).join("\n");
      svg += `<text x="${x(i)}" y="274" text-anchor="middle" font-weight="${i===selected?750:450}">${small && i%2===0 && i!==selected?'':i+1}</text>
        <rect x="${x(i)-gap/2}" y="25" width="${gap}" height="254" fill="transparent" data-map="${i}" cursor="pointer">
        <title>Карта ${p.seed}\n${tip}</title></rect>`;
    });
    chart.innerHTML = svg + `<text x="${width/2+20}" y="298" text-anchor="middle">Номер карты внутри цели</text></g>`;
    const stops = ["Дерево", "Стол", "Дер. кирка", "Камень", "Кам. кирка", "Руда видна", "Железо"];
    const count = {place_table:2, make_wood_pickaxe:3, collect_stone:4, make_stone_pickaxe:5, collect_iron:7}[goal.value];
    const heads = ["Модель", ...stops.slice(0, count), "Без эффекта", "Исход · шаг"];
    let html = '<div class="scroll"><table><thead><tr>'+heads.map(h=>`<th>${h}</th>`).join("")+'</tr></thead><tbody>';
    points[selected].runs.forEach((r,j) => {
      const milestones = [...r.times.slice(0,5),r.ore,r.times[5]].slice(0,count);
      html += `<tr><td style="color:${colors[j]};font-weight:650">${labels[j]}</td>` +
        milestones.map(s=>`<td>${s??'—'}</td>`).join("") +
        `<td>${r.empty}</td><td class="${r.won?'g-win':'g-loss'}">${status(r)} · ${r.steps}</td></tr>`;
    });
    if (small) {
      const runs = points[selected].runs;
      const cells = runs.map(r=>[...r.times.slice(0,5),r.ore,r.times[5]].slice(0,count).concat(r.empty,r.steps));
      html = '<div class="scroll"><table><thead><tr><th>Этап</th><th>SFT</th><th>Сид 0</th><th>Сид 1</th></tr></thead><tbody>';
      heads.slice(1).forEach((h,i) => {
        html += `<tr><td>${h}</td>` + cells.map((c,j) => i===c.length-1 ?
          `<td class="${runs[j].won?'g-win':'g-loss'}">${runs[j].won?'✓':'×'} ${c[i]}</td>` :
          `<td>${c[i]??'—'}</td>`).join("") + '</tr>';
      });
    }
    el("events").innerHTML = html + "</tbody></table></div>";
    const group = points[selected].runs;
    const picked = group.map((r,j) => [labels[j], r]).filter(([,r]) => r.won).sort((a,b) => a[1].steps-b[1].steps);
    const texts = [];
    if (!picked.length) texts.push('Все три попытки закончились без цели. Самый низкий крестик означает самый короткий проигрыш.');
    else if (picked.length === 1) texts.push('Здесь справился только ' + picked[0][0] + '. Время до успеха с остальными сравнить нельзя.');
    else {
      const dt = picked.at(-1)[1].steps-picked[0][1].steps;
      texts.push(dt ? 'Среди успешных попыток самый короткий путь у ' + picked[0][0] + '. Разброс составил ' + dt + ' ходов.' : 'У всех успешных попыток одинаковое число шагов.');
    }
    const names = ['дерево','стол','деревянная кирка','камень','каменная кирка','железо'];
    const target = ['place_table','make_wood_pickaxe','collect_stone','make_stone_pickaxe','collect_iron'].indexOf(goal.value)+1;
    group.forEach((r,j) => {
      if (r.won) return;
      const last = r.times.slice(0,target).findLastIndex(v => v != null);
      let result = last < 0 ? 'не удалось собрать дерево' : 'последний пройденный этап — ' + names[last] + ' (шаг ' + r.times[last] + ')';
      if (target === 5 && last === 4) result += r.ore == null ? ', дальше руда в обзор не попала' : ', руда была видна, до добычи дело не дошло';
      texts.push(labels[j] + ' — ' + result + '.');
    });
    const caption = document.createElement('p');
    caption.className = 'reading';
    caption.textContent = 'Карта ' + points[selected].seed + '. ' + texts.join(' ');
    el('events').prepend(caption);

  }
  function populate() {
    const points = rows();
    map.replaceChildren(...points.map((p,i) => new Option(`${i+1} · ${p.seed}`,String(i))));
    const example = split.value === 'confirm' ? 30238962 : 30110952;
    let i = points.findIndex(p => p.seed === example);
    if (i<0) i = points.findIndex(p => p.runs.some(r=>r.won !== p.runs[0].won));
    map.value = String(Math.max(0,i));
    draw();
  }
  chart.addEventListener("click", ev => {
    const hit = ev.target.closest("[data-map]");
    if (hit) { map.value = hit.dataset.map; draw(); }
  });
  split.addEventListener("change",populate);
  goal.addEventListener("change",populate);
  map.addEventListener("change",draw);
  narrow.addEventListener("change",draw);
  populate();
})();
