'use strict';
const $ = id => document.getElementById(id);
const {pad} = Chart;
const city = $('city'), results = $('results'), canvas = $('chart');
const paper = document.createElement('canvas');
const hint = $('readout');
let selected = {name:'北京', lat:39.9075, lon:116.39723};
let manual = false, request, timer, data, geo, focusBody = '', scale = 1;

function coordinates({lat,lon}) {
    return Math.abs(lat).toFixed(5)+'° '+(lat<0?'S':'N')+'　'+Math.abs(lon).toFixed(5)+'° '+(lon<0?'W':'E');
}
function zone(offset) {
    // Round the label only. Ephemeris keeps the full longitude-based offset.
    const minutes = Math.round(Math.abs(offset)*60);
    return 'UTC'+(offset<0 && minutes ? '−' : '+')+pad(Math.floor(minutes/60))+':'+pad(minutes%60);
}
function timeLabel(c) {
    return (c.local?'当地平时':'东八区')+'（'+zone(c.offset)+'）';
}
function syncFields() {
    $('loc').textContent = manual ? '南纬、西经输入负数' :
        selected ? coordinates(selected) : '输入城市名称后，从列表选择地点';
    const lon = manual ? $('lon').valueAsNumber : selected?.lon;
    $('timeNote').textContent = !$('local').checked ? 'UTC+08:00 · 北京时间' :
        (Number.isFinite(lon) && Math.abs(lon)<=180 ? zone(lon/15)+' · 按经度换算' : '按观测点经度换算');
    $('error').hidden = true;
}
function hideSearch() {
    clearTimeout(timer);
    request?.abort();
    request = null;
    results.hidden = true;
}
function notice(message) {
    const p = document.createElement('p');
    p.textContent = message;
    results.replaceChildren(p);
    results.hidden = false;
}
async function lookupCity(name, signal) {
    const params = new URLSearchParams({name,count:8,language:'zh',format:'json'});
    const res = await fetch('https://geocoding-api.open-meteo.com/v1/search?'+params, {signal});
    if (!res.ok) throw new Error('HTTP '+res.status);
    const json = await res.json();
    return (json.results || []).filter(p=>p.name && Number.isFinite(p.latitude) &&
        Number.isFinite(p.longitude) && Math.abs(p.latitude)<=90 && Math.abs(p.longitude)<=180);
}

// Chinese city records may be indexed only with 市 (厦门市) or without it
// (北京). Keep the original query, including any regional qualifier.
async function findPlaces(term, signal) {
    const names = [term];
    if (/^\p{Script=Han}{2,}$/u.test(term)) {
        if (!term.endsWith('市')) names.push(term+'市');
        else if (term.length>2) names.push(term.slice(0,-1));
    }
    const answers = await Promise.allSettled(names.map(name=>lookupCity(name,signal)));
    const unique = new Map();
    for (const answer of answers) {
        if (answer.status!=='fulfilled') continue;
        for (const p of answer.value) {
            const key = p.id ?? [p.name,p.latitude,p.longitude].join('/');
            if (!unique.has(key)) unique.set(key,p);
        }
    }
    const failed = answers.find(a=>a.status==='rejected');
    if (!unique.size && failed) throw failed.reason;
    const places = [...unique.values()];
    if (names.length>1) {
        places.sort((a,b)=>Number(names.includes(b.name))-Number(names.includes(a.name)) ||
            (b.population || 0)-(a.population || 0));
    }
    return places;
}

async function search() {
    hideSearch();
    const term = city.value.trim();
    if (term.length<2) return notice('请至少输入两个字符。');
    const controller = new AbortController();
    request = controller;
    const timeout = setTimeout(()=>controller.abort('timeout'), 10000);
    notice('正在搜索城市…');
    try {
        const places = await findPlaces(term,controller.signal);
        if (controller!==request) return;
        if (!places.length) return notice('未找到地点，请换用拼音、英文名或输入经纬度。');
        results.replaceChildren();
        for (const p of places) {
            const item = document.createElement('button');
            item.type = 'button';
            const place = {name:p.name, lat:p.latitude, lon:p.longitude};
            item.textContent = [...new Set([p.name,p.admin2,p.admin1,p.country].filter(Boolean))].join(' · ');
            const detail = document.createElement('small');
            detail.textContent = coordinates(place);
            item.append(detail);
            item.onclick = () => {
                selected = place;
                city.value = p.name;
                hideSearch();
                syncFields();
            };
            results.append(item);
        }
    } catch (error) {
        if (controller===request) {
            notice('城市查询失败，请检查网络后重试，或点“输入经纬度”。');
        }
    } finally {
        clearTimeout(timeout);
    }
}
city.oninput = e => {
    hideSearch();
    selected = null;
    syncFields();
    if (!e.isComposing && city.value.trim().length>=2) timer = setTimeout(search,400);
};
city.oncompositionend = () => city.oninput({isComposing:false});
city.onkeydown = e => {
    if (e.isComposing) return;
    if (e.key==='Enter') {
        e.preventDefault();
        search();
    } else if (e.key==='ArrowDown' && !results.hidden) {
        e.preventDefault();
        results.querySelector('button')?.focus();
    } else if (e.key==='Escape') hideSearch();
};
$('search').onclick = search;
document.addEventListener('click', e=>{if (!$('place').contains(e.target)) hideSearch();});
$('manual').onclick = () => {
    hideSearch();
    manual = !manual;
    $('place').hidden = manual;
    $('manualFields').hidden = !manual;
    $('manual').textContent = manual ? '搜索城市' : '输入经纬度';
    $('placeLabel').htmlFor = manual ? 'lat' : 'city';
    for (const key of ['lat','lon']) {
        $(key).disabled = !manual;
        if (manual && selected) $(key).value = selected[key];
    }
    syncFields();
};
for (const key of ['lat','lon','east','local']) $(key).oninput = syncFields;
$('year').value = new Date().getFullYear();
$('prev').onclick = ()=>$('year').stepDown();
$('next').onclick = ()=>$('year').stepUp();
$('help').onclick = ()=>$('guide').showModal();
$('closeGuide').onclick = ()=>$('guide').close();

function hideHint() {
    $('marker').hidden = hint.hidden = true;
}

// Downsample the high-resolution chart to screen pixels explicitly. Letting
// CSS alone shrink the print canvas can skip strokes in the grid and glyphs.
function preview() {
    if (!geo) return;
    const width = Math.min(paper.width,Math.round($('sheet').clientWidth*devicePixelRatio));
    if (!width) return;
    canvas.width = width;
    canvas.height = Math.round(width*paper.height/paper.width);
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(paper,0,0,canvas.width,canvas.height);
}
new ResizeObserver(preview).observe($('sheet'));

function displayOptions() {
    return {
        stars:$('stars').checked, light:$('light').checked, focus:focusBody,
        lowerTransit:$('lowerTransit').checked, meridianRa:$('meridianRa').checked
    };
}

function redraw() {
    hideHint();
    if (!data) return;
    geo = Chart.draw(paper,data,displayOptions());
    preview();
    $('wide').hidden = !geo.full;
    for (const button of $('legend').children) {
        button.setAttribute('aria-pressed',String(button.dataset.id===focusBody));
        button.classList.toggle('dim',Boolean(focusBody && focusBody!==button.dataset.id));
    }
}
for (const [body,[name,color]] of Object.entries(Ephemeris.planets)) {
    const button = document.createElement('button');
    button.dataset.id = body;
    button.style.setProperty('--dot',color);
    button.textContent = name;
    button.title = '突出显示'+name+'，再次点击恢复全部';
    button.onclick = () => {
        focusBody = body===focusBody ? '' : body;
        redraw();
    };
    $('legend').append(button);
}
for (const key of ['stars','light','lowerTransit','meridianRa']) $(key).onchange = redraw;
function zoom(value) {
    const pane = $('viewport');
    const center = (pane.scrollLeft+pane.clientWidth/2)/scale;
    scale = Math.min(4,Math.max(1,value));
    $('sheet').style.width = (scale*100)+'%';
    pane.scrollLeft = center*scale-pane.clientWidth/2;
    $('scale').textContent = scale*100+'%';
    $('smaller').disabled = scale===1;
    $('larger').disabled = scale===4;
    hideHint();
}
$('larger').onclick = ()=>zoom(scale+0.5);
$('smaller').onclick = ()=>zoom(scale-0.5);
$('scale').onclick = ()=>zoom(1);
$('expand').onclick = () => {
    hideHint();
    const on = $('board').classList.toggle('expanded');
    document.body.style.overflow = on?'hidden':'';
    $('expand').setAttribute('aria-label',on?'收起图表':'展开图表');
    $('expand').querySelector('svg').innerHTML = on?'<use href="#close"/>':
        '<path d="M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5"/>';
};
window.addEventListener('keydown', e => {
    if (e.key!=='Escape') return;
    hideHint();
    hideSearch();
    if ($('board').classList.contains('expanded')) $('expand').click();
});
window.addEventListener('scroll',hideHint,true);
window.addEventListener('resize',hideHint);

function clock(h) {
    if (!Ephemeris.valid(h)) return '—';
    const minutes = Math.round((h+12)*60)+720;
    return (minutes>=1440?'+':'')+pad(Math.floor(minutes/60)%24)+':'+pad(minutes%60);
}
function showNight(e) {
    if (!data || !$('busy').hidden) return;
    const box = canvas.getBoundingClientRect();
    const position = (e.clientY-box.top)/box.height;
    if (position*geo.height<geo.top || position*geo.height>geo.bottom) return hideHint();
    const i = geo.rowAt(position);
    const row = data.rows[i], d = data.c.date(i);
    const cells = values => '<tr>'+values.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
    const bodies = {Sun:['太阳'],Moon:['月球'],...Ephemeris.planets};
    if ($('stars').checked) {
        for (const [id,[name]] of Object.entries(Ephemeris.stars)) bodies[id] = [name];
    }
    let table = cells(['天体','升起','上中天','落下']);
    for (const [id,[name,color]] of Object.entries(bodies)) {
        const mark = color ? '<i style="--dot:'+color+'"></i>' : '';
        table += cells([mark+name,
            clock(row.rise[id]),clock(row.transit[id]),clock(row.set[id])]);
    }
    hint.innerHTML = '<strong>'+data.c.year+' 年 '+(d.getUTCMonth()+1)+' 月 '+d.getUTCDate()+
        ' 日夜间</strong>　+ 次日<table>'+table+'</table>昏影终 '+clock(row.twilight.Dusk)+
        '　晨光始 '+clock(row.twilight.Dawn);
    $('marker').style.top = (geo.y(i)*100/geo.height)+'%';
    $('marker').hidden = hint.hidden = false;
    const left = e.clientX+hint.offsetWidth+22>innerWidth ? e.clientX-hint.offsetWidth-16 : e.clientX+16;
    hint.style.left = Math.max(6,left)+'px';
    hint.style.top = Math.max(5,Math.min(innerHeight-hint.offsetHeight-6,e.clientY-90))+'px';
}
canvas.onpointermove = e=>{if(e.pointerType==='mouse') showNight(e);};
canvas.onpointerleave = e=>{if(e.pointerType==='mouse') hideHint();};
canvas.onclick = showNight;
document.addEventListener('pointerdown',e=>{if(e.target!==canvas) hideHint();});

function heading(c) {
    $('chartName').textContent = c.year+' 年　'+c.name;
    const location = document.createElement('span');
    location.textContent = coordinates(c);
    $('subtitle').replaceChildren(timeLabel(c),location);
}
function progress(n,label) {
    $('stage').textContent = label+'　'+Math.floor(n*100)+'%';
    $('progress').value = n;
}
function fail(message) {
    $('error').hidden = false;
    $('error').textContent = message;
}
async function generate(e) {
    e?.preventDefault();
    if ($('generate').disabled) return;
    if (!manual && !selected) {
        city.focus();
        search();
        return;
    }
    const place = manual ? {name:'自定义地点',lat:$('lat').valueAsNumber,lon:$('lon').valueAsNumber} : selected;
    const previous = data;
    try {
        const c = Ephemeris.context({...place,year:$('year').valueAsNumber,local:$('local').checked});
        hideSearch();
        hideHint();
        $('error').hidden = $('generate').disabled = $('save').disabled = true;
        $('busy').hidden = false;
        $('plot').classList.add('loading');
        heading(c);
        progress(0,'准备星历');
        const calculated = await Ephemeris.calculate(c,progress);
        progress(0.99,'正在绘图');
        await new Promise(resolve=>setTimeout(resolve,0));
        const {rows, moons, raOffset} = calculated;
        // Keep the rendered layers but let the minute grids be collected.
        data = {c, rows, moons, raOffset, skies:Sky(calculated)};
        focusBody = '';
        redraw();
        zoom(1);
        $('viewport').scrollTo(0,0);
    } catch (err) {
        console.error(err);
        fail('生成失败，请检查参数和配套文件。'+String(err));
        data = previous;
        if (data) {
            heading(data.c);
            redraw();
        } else $('stage').textContent = '未能生成图表，请检查参数后重试。';
    } finally {
        $('generate').disabled = false;
        $('save').disabled = !data;
        $('busy').hidden = Boolean(data);
        $('plot').classList.toggle('loading',!data);
    }
}
$('settings').onsubmit = generate;

$('save').onclick = () => {
    if (!data) return;
    // Pending form edits must never retitle the last completed chart.
    const {c} = data;
    const title = (c.name==='自定义地点'?'':c.name+'　')+c.year+' 年行星年历';
    const subtitle = coordinates(c)+'　·　'+timeLabel(c);
    const page = Chart.exportPage(paper,geo,title,subtitle,displayOptions());
    const filename = '行星年历-'+c.year+'-'+c.name+(c.local?'-当地平时':'-东八区')+'.png';
    page.toBlob(blob=>{
        page.width = page.height = 0;
        if (!blob) return fail('导出失败，请释放浏览器内存后重试。');
        const link = document.createElement('a');
        link.download = filename;
        link.href = URL.createObjectURL(blob);
        link.click();
        setTimeout(()=>URL.revokeObjectURL(link.href),30000);
    });
};
syncFields();
zoom(1);
generate();
