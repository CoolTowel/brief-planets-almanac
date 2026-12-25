const Chart = (() => {
    const pad = n => String(n).padStart(2, '0');
    const {valid, planets, stars} = Ephemeris;
    const styles = {rise: [6,1.75,1,1.75], set: [8,4], transit: []};
    const suffix = {rise: '出', set: '没', transit: '上中天'};

    // Keep the original north-up geometry. Coordinates of the light polygon
    // are in a unit disk with positive y pointing towards the illuminated limb.
    function drawMoon(ctx, m, x, y, r) {
        ctx.save();
        ctx.translate(x, y);
        ctx.scale(r, -r);
        ctx.beginPath();
        ctx.arc(0,0,1,0,2*Math.PI);
        if (m.phase === 0) {
            ctx.lineWidth = 0.15;
            ctx.strokeStyle = '#aeae9f';
            ctx.stroke();
            ctx.restore();
            return;
        }
        if (m.special) {
            ctx.fillStyle = '#262626';
            ctx.fill();
        }
        ctx.save();
        ctx.rotate(m.angle);
        const phase = m.special ? m.phase+0.0001 : Math.min(335, Math.max(25, m.phase+0.0001));
        const cos = Math.cos(Ephemeris.radians(phase));
        const k = 1.0005;
        const cross = Math.sqrt((k*k-1)/(1/(cos*cos)-1));
        ctx.fillStyle = '#fffde6';
        if (cross < 1) {
            const a = Math.asin(Math.sign(cos)*cross);
            const b = Math.acos(Math.sqrt(1-cross*cross)/k);
            ctx.beginPath();
            ctx.arc(0,0,1,a,Math.PI-a);
            ctx.ellipse(0,0,k,k*Math.abs(cos),0,
                Math.sign(cos)*(Math.PI-b),Math.sign(cos)*b,cos>0);
            ctx.closePath();
            ctx.fill();
        } else if (cos < 0) ctx.fill();
        ctx.restore();
        if (m.special) {
            ctx.rotate(m.pole);
            ctx.fillStyle = 'rgba(77,77,77,.4)';
            for (const outline of maria) {
                ctx.beginPath();
                // Canvas y is already inverted by the disk transform.
                for (const [u,v] of outline) ctx.lineTo(u,v);
                ctx.fill();
            }
        }
        ctx.restore();
    }

    // Same aspect as render.py: one hour across spans fourteen night rows.
    // Size the white page around the two curved strips, not the reverse.
    function layout({rows,c,moons}) {
        const last = c.days-1, top = 32, bottom = top+972;
        const dy = (bottom-top)/last, dx = 14*dy, band = 0.8*dx;
        const full = rows.some(r=>!valid(r.set.Sun) || !valid(r.rise.Sun) || r.set.Sun>=r.rise.Sun);
        const start = full ? -12 : Math.min(...rows.map(r=>r.set.Sun));
        const end = full ? 12 : Math.max(...rows.map(r=>r.rise.Sun));
        const visible = moons.filter(m=>{
            const bleed = m.special ? 2 : 0.1;
            return full || (m.h>=rows[m.i].set.Sun-bleed && m.h<=rows[m.i].rise.Sun+bleed);
        });
        const minX = Math.min(start*dx-band-32, ...visible.map(m=>m.h*dx-10));
        const maxX = Math.max(end*dx+band+32, ...visible.map(m=>m.h*dx+10));
        const width = maxX-minX, height = bottom+32;
        const x = h=>h*dx-minX;
        const y = i=>top+i*dy;
        const left = i=>x(full ? start : rows[i].set.Sun);
        const right = i=>x(full ? end : rows[i].rise.Sun);
        function atEdge(sign, yy) {
            const edge = sign<0 ? left : right;
            const pos = Math.min(last, Math.max(0, (yy-top)/dy));
            const i = Math.floor(pos);
            return edge(i)+(pos-i)*(edge(Math.min(last,i+1))-edge(i));
        }
        const rowAt = f=>Math.max(0,Math.min(last,Math.round((f*height-top)/dy)));
        return {width,height,top,bottom,dx,dy,x,y,left,right,start,end,band,full,last,visible,atEdge,rowAt};
    }

    function line(ctx,x1,y1,x2,y2,color='#000',weight=0.5) {
        ctx.beginPath();
        ctx.moveTo(x1,y1);
        ctx.lineTo(x2,y2);
        ctx.strokeStyle = color;
        ctx.lineWidth = weight;
        ctx.stroke();
    }

    function frame({last,y}, left, right) {
        const path = new Path2D();
        path.moveTo(left(0),y(0));
        for (let i=1; i<=last; i++) path.lineTo(left(i),y(i));
        for (let i=last; i>=0; i--) path.lineTo(right(i),y(i));
        path.closePath();
        return path;
    }

    function grid(ctx,geo,data,meridianRa) {
        const {top,bottom,start,end,last,x,y,dx} = geo;
        const {c,raOffset} = data;
        // Each vertical has one dot per night. Sunday cross-lines use the
        // same dot spacing and coincide exactly with the calendar numbers.
        ctx.fillStyle = '#bfbfbf';
        const radius = Math.sqrt(0.5)/2;
        for (let i=0; i<=last; i++) {
            const step = c.date(i).getUTCDay()===0 ? 1 : 7;
            ctx.beginPath();
            for (let j=Math.floor(start)*14; j<=Math.ceil(end)*14; j+=step) {
                if (j===0) continue;
                ctx.moveTo(x(j/14)+radius,y(i));
                ctx.arc(x(j/14),y(i),radius,0,2*Math.PI);
            }
            ctx.fill();
        }
        line(ctx,x(0),top,x(0),bottom,'white');
        const ticks = [];
        if (!meridianRa) return ticks;
        for (let ra=0; ra<24; ra+=0.25) {
            const yy = y(((ra-raOffset+24)%24)*365.25636042/24-1);
            const major = Number.isInteger(ra);
            const tick = dx*(major ? 0.175 : 0.075);
            line(ctx,x(0)-tick,yy,x(0)+tick,yy,'white');
            ticks.push(Lettering.box(x(0),yy,tick,0.25));
            if (major && yy>top+4 && yy<bottom-4) {
                const run = Lettering.digits(ra,x(0.225),yy,true);
                Lettering.paint(ctx,run,'white');
                ticks.push(...run.map(g=>g.bounds));
            }
        }
        return ticks;
    }

    // Calendar names stay centred within their actual month. The day number
    // can move inside its strip, never the row or its corresponding event.
    function dateRun(text, sign, yy, geo, months) {
        const {atEdge,band,dx} = geo;
        const target = atEdge(sign,yy)+sign*0.2*dx;
        const half = String(text).length*2.5;
        let best;
        for (const shift of [0,0.75,-0.75,1.5,-1.5,2.25,-2.25,3,-3]) {
            const cy = yy+shift;
            const edges = [atEdge(sign,cy-3.5),atEdge(sign,cy+3.5)];
            const low = Math.max(...edges)+(sign<0 ? -band : 0)+half+0.8;
            const high = Math.min(...edges)+(sign>0 ? band : 0)-half-0.8;
            const nearby = months.filter(b=>b.y0<cy+4.5 && b.y1>cy-4.5);
            const choices = [target,...nearby.flatMap(b=>[b.x0-half-1,b.x1+half+1])];
            for (const candidate of choices) {
                const cx = Math.max(low,Math.min(high,candidate));
                const bounds = Lettering.box(cx,cy,half,3.5);
                const overlap = nearby.filter(b=>Lettering.hits(b,bounds,0.9)).length;
                const score = 1000*overlap+Math.abs(shift)*50+Math.abs(cx-target);
                if (!best || score<best.score) best = {cx,cy,score};
            }
            if (best.score<1000) break;
        }
        return Lettering.digits(text,best.cx,best.cy);
    }

    function calendar(ctx,geo,c) {
        const {x,y,top,bottom,last,left,right,band,dy,start,end} = geo;
        const months = [], dates = [];
        const rules = [
            [left(0)-band,right(0)+band,top,1],
            [left(last)-band,right(last)+band,bottom,1]
        ];
        for (const sign of [-1,1]) {
            const edge = sign<0 ? left : right;
            const outer = i=>edge(i)+sign*band;
            const monthPaths = Array.from({length:12},()=>[]);
            const strip = frame(geo,edge,outer);
            ctx.fillStyle = '#e8f6fc';
            ctx.fill(strip);
            ctx.strokeStyle = '#000';
            ctx.lineWidth = 0.5;
            ctx.beginPath();
            ctx.moveTo(outer(0),top);
            for (let i=1; i<=last; i++) ctx.lineTo(outer(i),y(i));
            ctx.stroke();
            const weeks = [];
            for (let i=0; i<=last; i++) {
                const date = c.date(i+Number(sign>0));
                if (date.getUTCFullYear()===c.year) {
                    monthPaths[date.getUTCMonth()].push({x:edge(i)+sign*band*0.57/0.8,y:y(i)});
                    if (i && date.getUTCDate()===1) {
                        rules.push([Math.min(edge(i),outer(i)),Math.max(edge(i),outer(i)),y(i),0.5]);
                    }
                }
                if (c.date(i).getUTCDay()===0) weeks.push([date.getUTCDate(),y(i)+dy/2-2]);
            }
            const names = monthPaths.flatMap((points,j)=>Lettering.monthName(j,points));
            months.push(...names);
            const bounds = names.map(g=>g.bounds);
            for (const [day,yy] of weeks) dates.push(...dateRun(day,sign,yy,geo,bounds));
        }

        // Interrupt the month rules where the actual digits cross them.
        const boxes = dates.map(g=>g.bounds).sort((a,b)=>a.x0-b.x0);
        for (const [lo,hi,yy,weight] of rules) {
            let cursor = lo;
            for (const b of boxes) {
                const margin = 0.35+weight/2;
                if (yy<b.y0-margin || yy>b.y1+margin || b.x1+1<lo || b.x0-1>hi) continue;
                if (b.x0-1>cursor) line(ctx,cursor,yy,b.x0-1,yy,'black',weight);
                cursor = Math.max(cursor,b.x1+1);
            }
            if (cursor<hi) line(ctx,cursor,yy,hi,yy,'black',weight);
        }
        for (let h=Math.ceil(start); h<=end; h++) {
            const hour = (h+12)%12 || 12;
            for (const yy of [top-6.5,bottom+6.5]) {
                Lettering.paint(ctx,Lettering.digits(hour,x(h),yy),'black');
            }
        }
        return [...months,...dates];
    }

    function tracks(ctx,geo,rows,options) {
        const {full,x,y,last} = geo;
        const specs = [], twilight = [];
        function curve(get, spec) {
            const {color,weight=0.5,key,selected=true} = spec;
            ctx.strokeStyle = color;
            ctx.lineWidth = weight;
            ctx.setLineDash(styles[key] || []);
            ctx.globalAlpha = selected ? 1 : 0.14;
            let points = [];
            function flush() {
                if (points.length>1) {
                    ctx.beginPath();
                    for (const p of points) ctx.lineTo(p.x,p.y);
                    ctx.stroke();
                    if (spec.twilight) twilight.push({points});
                    if (spec.twilight || spec.lowerTransit) {
                        for (const end of ['top','bottom']) {
                            const piece = points.filter(p=>end==='top' ? p.i<45 : p.i>last-45);
                            if (piece.length<2) continue;
                            const side = piece[Math.floor(piece.length/2)].h>=0 ? 1 : -1;
                            const offset = spec.lowerTransit ? side*6.5 : spec.offset;
                            specs.push({...spec,end,offset,path:Lettering.track(piece)});
                        }
                    } else if (selected && spec.text) {
                        specs.push({...spec,path:Lettering.track(points)});
                    }
                }
                points = [];
            }
            rows.forEach((row,i)=>{
                const h = get(row);
                if (!valid(h) || (!full && (h<row.set.Sun-0.2 || h>row.rise.Sun+0.2))) {
                    flush();
                    return;
                }
                if (points.length && Math.abs(points.at(-1).h-h)>12) flush();
                points.push({h,i,x:x(h),y:y(i)});
            });
            flush();
            ctx.globalAlpha = 1;
            ctx.setLineDash([]);
        }
        if (full) {
            curve(r=>r.rise.Sun,{color:'#e3f5ff'});
            curve(r=>r.set.Sun,{color:'#e3f5ff'});
        }
        if (options.lowerTransit) {
            // The existing midnight hour-angle estimate, not a new event search.
            curve(r=>r.eot,{color:'white',text:'太阳下中天',lowerTransit:true});
        }
        curve(r=>r.twilight.Dusk,{color:'#bfbfbf',text:'天文昏影终',twilight:true,offset:5});
        curve(r=>r.twilight.Dawn,{color:'#bfbfbf',text:'天文晨光始',twilight:true,offset:-5});
        if (options.stars) {
            for (const [body,[name]] of Object.entries(stars)) {
                for (const key of ['rise','set']) {
                    curve(r=>r[key][body],{body,key,color:'white',weight:0.5,
                        selected:!options.focus,text:name+suffix[key]});
                }
            }
        }
        for (const key of ['rise','transit','set']) {
            for (const [body,[name,color]] of Object.entries(planets)) {
                if (!(body in rows[0][key])) continue;
                const inner = body==='Venus' || body==='Mercury';
                const side = inner ? (key==='rise' ? -1 : 1) : 0;
                curve(r=>r[key][body],{body,key,color,planet:true,outer:!inner,side,
                    weight:options.focus===body ? 1.35 : 0.8,text:name+suffix[key],
                    selected:!options.focus || options.focus===body});
            }
        }
        return {specs,twilight};
    }

    function draw(canvas, data, options) {
        const geo = layout(data);
        const {width,height,x,y,left,right,top,bottom,dx,dy,visible} = geo;
        // Render the paper at 300 dpi, keeping large 24-hour maps within
        // the canvas area supported by mobile browsers.
        const scale = Math.min(300/72,Math.sqrt(15_800_000/(width*height)));
        canvas.width = Math.round(width*scale);
        canvas.height = Math.round(height*scale);
        const ctx = canvas.getContext('2d');
        ctx.scale(canvas.width/width,canvas.height/height);
        ctx.fillStyle = 'white';
        ctx.fillRect(0,0,width,height);
        const night = frame(geo,left,right);
        ctx.save();
        ctx.clip(night);
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(data.skies[Number(options.light)],x(-12),top-dy/2,24*dx,bottom-top+dy);
        const ticks = grid(ctx,geo,data,options.meridianRa);
        const {specs,twilight} = tracks(ctx,geo,data.rows,options);
        ctx.restore();
        const calendarText = calendar(ctx,geo,data.c);
        ctx.lineWidth = 1;
        ctx.strokeStyle = 'black';
        ctx.stroke(night);
        const radius = m=>dx*(m.special ? 0.13 : 0.075);
        const moons = visible.map(m=>Lettering.box(x(m.h),y(m.i),radius(m)));
        Lettering.annotate(ctx,geo,specs,moons,ticks,twilight);
        for (const m of visible) drawMoon(ctx,m,x(m.h),y(m.i),radius(m));
        Lettering.paint(ctx,calendarText,'black');
        return geo;
    }
    // Keep the key below the time axis. The samples use the chart's own
    // colours and dash patterns, with a little extra space between groups.
    function legend(ctx, width, y, sans, options) {
        const ink = '#47535d';
        const entries = [
            ...Object.values(planets).map(([name,color])=>({name,color,sample:12})),
            {name:'升起',key:'rise',sample:27},
            {name:'上中天',key:'transit',sample:27},
            {name:'落下',key:'set',sample:27}
        ];
        ctx.font = '8px '+sans;
        ctx.textAlign = 'left';
        ctx.fillStyle = ink;
        const lengths = entries.map(item=>item.sample+4+ctx.measureText(item.name).width);
        const total = lengths.reduce((sum,n)=>sum+n,0);
        const gap = Math.min(11,(width-64-total)/entries.length);
        let x = (width-total-gap*entries.length)/2;
        entries.forEach(({sample,name,color,key},i)=>{
            if (key==='rise') {
                line(ctx,x,y-4,x,y+4,'#c4cbd0');
                x += gap;
            }
            ctx.setLineDash(key ? styles[key] : []);
            line(ctx,x,y,x+sample,y,color || ink,key ? 0.75 : 1.5);
            ctx.fillText(name,x+sample+4,y);
            x += lengths[i]+gap;
        });
        ctx.setLineDash([]);

        const notes = ['灰线为天文晨昏线'];
        if (options.stars) notes.push('白色点划线和虚线为恒星出没');
        if (options.light) notes.push('浅蓝色带为月光');
        if (options.lowerTransit) notes.push('白色曲线为太阳下中天（近似）');
        if (options.meridianRa) notes.push('午夜刻度为上中天赤经（小时）');
        if (options.focus) notes.push('突出显示'+planets[options.focus][0]);
        ctx.textAlign = 'center';
        ctx.font = '7px '+sans;
        ctx.fillStyle = '#66737d';
        ctx.fillText(notes.join('　·　'),width/2,y+16,width-64);
    }

    // Compose the export from the same rendered paper, independent of screen
    // size and zoom. All distances below use the chart's typographic points.
    function exportPage(paper, geo, title, subtitle, options) {
        const {width,height} = geo;
        const header = 44, footer = 45;
        const page = document.createElement('canvas');
        const scale = Math.min(paper.width/width,Math.sqrt(15_800_000/(width*(height+header+footer))));
        page.width = Math.round(width*scale);
        const plotHeight = Math.round(paper.height*page.width/paper.width);
        const plotTop = Math.round(header*scale);
        page.height = plotTop+plotHeight+Math.round(footer*scale);
        const ctx = page.getContext('2d');
        ctx.fillStyle = 'white';
        ctx.fillRect(0,0,page.width,page.height);
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(paper,0,plotTop,page.width,plotHeight);
        ctx.scale(page.width/width,page.height/(header+height+footer));

        const sans = getComputedStyle(document.documentElement).getPropertyValue('--chart-font');
        ctx.textBaseline = 'middle';
        ctx.textAlign = 'center';
        ctx.fillStyle = '#1f2b35';
        ctx.font = '16px '+sans;
        ctx.fillText(title,width/2,24,width-64);
        ctx.fillStyle = '#53616c';
        ctx.font = '9px '+sans;
        ctx.fillText(subtitle,width/2,43,width-64);
        legend(ctx,width,header+height+7,sans,options);
        return page;
    }
    return {draw,pad,exportPage};
})();
