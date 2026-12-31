const $ = id => document.getElementById(id);
const menu = document.querySelector('.menu');
const nav = $('navigation');
function toggleMenu(open) {
  menu.setAttribute('aria-expanded', String(open));
  nav.classList.toggle('open', open);
}
menu.onclick = () => toggleMenu(!nav.classList.contains('open'));
document.addEventListener('click', e => {
  if (!menu.contains(e.target)) toggleMenu(false);
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && nav.classList.contains('open')) {
    toggleMenu(false);
    menu.focus();
  }
});
const sectionLinks = [...nav.querySelectorAll('a')];
const sections = sectionLinks.map(link => document.querySelector(link.hash));
function markSection() {
  const current = sections.findLastIndex(s => s.getBoundingClientRect().top <= innerHeight * 0.35);
  sectionLinks.forEach((link, i) => {
    if (current === i) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll', markSection, { passive: true });
markSection();

const stills = [
  ['close', '近距离追踪', '探路者持枪近距离追踪移动靶'],
  ['track', '横向移动中的射击', '目标横向移动时，智能体向它开火'],
  ['reload', '重新装填', '智能体在移动靶前重新装填轻机枪'],
];
let stillIndex = 0;
function changeStill(direction) {
  stillIndex = (stillIndex + direction + stills.length) % stills.length;
  const [name, caption, alt] = stills[stillIndex];
  $('still').src = `assets/${name}.webp`;
  $('still').alt = alt;
  $('still-label').textContent = `0${stillIndex + 1} / 03　${caption}`;
}
$('prev-still').onclick = () => changeStill(-1);
$('next-still').onclick = () => changeStill(1);

const formatTime = centiseconds => (centiseconds / 100).toFixed(2) + ' s';
const keyNames = { MOUSE1: 'M1', LCTRL: 'Ctrl', LSHIFT: 'Shift', SPACE: 'Space' };

function setupReplay({ episodes, keys }) {
  const picker = $('episode');
  const scrub = $('timeline');
  const presets = document.querySelectorAll('[data-trial]');
  const play = $('play');
  let trial, points, tick, request, previousTime;
  let renderedStep, lastMask;
  for (const { id } of episodes) picker.add(new Option(String(id).padStart(3, '0'), id));

  function setPlaying(playing) {
    if (request) cancelAnimationFrame(request);
    request = null;
    play.setAttribute('aria-label', playing ? '暂停回合' : '播放回合');
    play.querySelector('use').setAttribute('href', playing ? '#pause' : '#triangle');
    if (playing) {
      if (tick >= trial.end) seek(0);
      previousTime = performance.now();
      request = requestAnimationFrame(advance);
    }
  }

  function advance(now) {
    const delta = Math.max(0, now - previousTime) * Number($('speed').value) / 10;
    previousTime = now;
    seek(Math.min(tick + delta, trial.end));
    if (tick < trial.end) request = requestAnimationFrame(advance);
    else setPlaying(false);
  }

  function displayKeys(mask) {
    if (lastMask === mask) return;
    lastMask = mask;
    const pressed = keys.filter((_, index) => mask & (1 << index));
    $('keys').replaceChildren(...pressed.map(key => {
      const el = document.createElement('kbd');
      el.textContent = keyNames[key] || key;
      return el;
    }));
    if (!pressed.length) $('keys').textContent = '无按键';
  }

  function seek(time) {
    tick = time;
    scrub.value = Math.floor(time);
    const stamp = formatTime(Math.floor(time));
    scrub.setAttribute('aria-valuetext', stamp);
    $('clock').textContent = stamp;
    const ended = tick >= trial.end;
    const index = points.findLastIndex(p => p.t <= tick);
    const step = ended ? points.length : index;
    if (step === renderedStep) return;
    renderedStep = step;
    const point = points[index];
    $('player').setAttribute('transform', `translate(${point.p}) rotate(${point.angle})`);
    $('dummy').setAttribute('transform', `translate(${point.d})`);
    $('path-player').setAttribute('d', point.playerPath);
    $('path-dummy').setAttribute('d', point.dummyPath);
    const killed = ended && trial.kill;
    $('dead').style.display = killed ? '' : 'none';
    $('dummy').children[1].style.display = killed ? 'none' : '';
    $('map-label').textContent = ended ? (killed ? '已击杀' : '回合超时') : `采样 ${String(index).padStart(2, '0')}`;
    for (const field of ['shield', 'hp']) {
      const value = killed ? 0 : point[field];
      $(field).textContent = `${value} / 100`;
      $(field + '-bar').value = value;
    }
    $('ammo').textContent = point.ammo < 0 ? '未拾枪' : `${point.ammo} / 35`;
    displayKeys(point.mask);
  }

  function choose(id) {
    setPlaying(false);
    trial = episodes[id - 1];
    picker.value = id;
    $('prev').disabled = id === 1;
    $('next').disabled = id === episodes.length;
    presets.forEach(b => b.setAttribute('aria-pressed', String(Number(b.dataset.trial) === id)));
    scrub.max = trial.end;
    $('duration').textContent = formatTime(trial.end);
    // 死亡事件可能先于最后一次采样。保留回调前的位置，避免把失效实体画在原点。
    const rows = trial.frames.filter(row => row[0] <= trial.end && row[4] !== null);
    const xs = rows.flatMap(r => [r[1], r[4]]);
    const ys = rows.flatMap(r => [r[2], r[5]]);
    const midX = (Math.max(...xs) + Math.min(...xs)) / 2;
    const midY = (Math.max(...ys) + Math.min(...ys)) / 2;
    const scale = Math.min(536 / (Math.max(...xs) - Math.min(...xs)), 226 / (Math.max(...ys) - Math.min(...ys)));
    const project = (x, y) => `${(340 + (x - midX) * scale).toFixed(1)} ${(170 + (y - midY) * scale).toFixed(1)}`;
    let playerPath = '', dummyPath = '';
    points = rows.map(([t, x, y, angle, tx, ty, hp, shield, ammo, mask]) => {
      const p = project(x, y), d = project(tx, ty);
      playerPath += (playerPath ? 'L' : 'M') + p;
      dummyPath += (dummyPath ? 'L' : 'M') + d;
      return { t, p, d, angle, hp, shield, ammo, mask, playerPath, dummyPath };
    });
    $('future-player').setAttribute('d', playerPath);
    $('future-dummy').setAttribute('d', dummyPath);
    lastMask = renderedStep = -1;
    seek(0);
  }

  picker.onchange = () => choose(Number(picker.value));
  $('prev').onclick = () => choose(trial.id - 1);
  $('next').onclick = () => choose(trial.id + 1);
  presets.forEach(b => b.onclick = () => choose(Number(b.dataset.trial)));
  play.onclick = () => setPlaying(!request);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) setPlaying(false);
  });
  scrub.oninput = () => {
    setPlaying(false);
    seek(Number(scrub.value));
  };
  function replay(id) {
    choose(id);
    document.querySelector('.replay-ui').scrollIntoView({ behavior: 'instant', block: 'center' });
    setPlaying(true);
  }
  $('watch').onclick = e => {
    e.preventDefault();
    replay(398);
  };
  $('view-episode').onclick = e => {
    e.preventDefault();
    replay(Number($('window').value));
  };
  choose(398);
  document.querySelector('.replay-ui').hidden = false;
}

function setupPlot(episodes) {
  const svg = $('curve');
  const windowEnd = $('window');
  const last = episodes.length;
  const totals = [0];
  for (const trial of episodes) totals.push(totals.at(-1) + Number(trial.kill));
  const rate = end => totals[end] - totals[end - 100];
  function draw() {
    const { width, height } = $('plot').getBoundingClientRect();
    const x = end => 46 + (end - 100) / (last - 100) * (width - 61);
    const y = value => 13 + (100 - value) * (height - 49) / 100;
    const ticks = width < 500 ? [100, 200, 300, last] : [100, 150, 200, 250, 300, 350, 400, last];
    const path = episodes.slice(99).map(({ id }, i) => `${i ? 'L' : 'M'}${x(id).toFixed(1)},${y(rate(id)).toFixed(1)}`).join('');
    svg.innerHTML = `
      <defs><linearGradient id="area" x2="0" y2="1"><stop stop-color="#ec5020" stop-opacity=".26"/><stop offset="1" stop-color="#ec5020" stop-opacity=".015"/></linearGradient></defs>
      ${[0, 25, 50, 75, 100].map(v => `<path stroke="#d8d8ce" d="M46 ${y(v)}H${x(last)}"/><text text-anchor="end" x="36" y="${y(v) + 4}">${v}%</text>`).join('')}
      ${ticks.map(id => `<text text-anchor="middle" x="${x(id)}" y="${height - 8}">${id}</text>`).join('')}
      <path d="${path}V${y(0)}H46Z" fill="url(#area)"/>
      <path d="${path}" fill="none" stroke="#df481e" stroke-width="2.6" stroke-linejoin="round"/>
      <line id="guide" stroke="#293235" stroke-dasharray="4 4" y1="${y(100)}" y2="${y(0)}"/>
      <circle id="marker" fill="#e9461e" stroke="#fffaf2" stroke-width="2.5" r="6.5"/>`;
    function show() {
      const id = Number(windowEnd.value);
      const caption = `第 ${id - 99}–${id} 局 · ${rate(id)}%`;
      $('window-stat').textContent = caption;
      windowEnd.setAttribute('aria-valuetext', caption);
      $('guide').setAttribute('x1', x(id));
      $('guide').setAttribute('x2', x(id));
      $('marker').setAttribute('cx', x(id));
      $('marker').setAttribute('cy', y(rate(id)));
      $('view-episode').firstChild.textContent = `回看第 ${id} 局 `;
    }
    windowEnd.oninput = show;
    windowEnd.onpointermove = e => {
      if (e.pointerType !== 'mouse' || e.buttons) return;
      windowEnd.value = Math.round(100 + (last - 100) * e.offsetX / windowEnd.clientWidth);
      show();
    };
    show();
  }
  $('curve-figure').hidden = false;
  new ResizeObserver(draw).observe($('plot'));
}

async function load() {
  const response = await fetch('assets/trials.json');
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const data = await response.json();
  setupReplay(data);
  setupPlot(data.episodes);
  $('load-status').hidden = true;
}
load().catch(error => {
  console.error('训练记录读取失败', error);
  $('load-status').innerHTML = '无法加载回放数据。请刷新页面，或<a href="assets/episodes.csv">下载回合统计</a>。';
});
