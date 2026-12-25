// Paper coordinates are typographic points. Work from the displayed paths,
// independently of time conversion, sampling, and the event searches.
const Lettering = (() => {
    const outlines = new Map();
    const fontSize = 9;
    const distance = (a, b) => Math.hypot(b.x-a.x, b.y-a.y);
    const box = (x,y,w,h=w) => ({x0:x-w, x1:x+w, y0:y-h, y1:y+h});
    const hits = (a,b,gap=0) => a.x0<b.x1+gap && a.x1>b.x0-gap &&
        a.y0<b.y1+gap && a.y1>b.y0-gap;

    function glyph(ch, x, y, angle=0, month=false) {
        const face = month ? monthGlyphs : chartGlyphs;
        const [advance, left, bottom, right, top, path] = face[ch];
        if (!outlines.has(path)) outlines.set(path, new Path2D(path));
        const unit = (month ? 10 : fontSize)/1000;
        const cos = Math.cos(angle), sin = Math.sin(angle);
        // Use a common baseline per face. Centring each individual ink box
        // would shift short marks such as the single stroke of 一.
        const ox = advance/2, oy = month ? 390 : 375;
        const dx = ((left+right)/2-ox)*unit, dy = (oy-(top+bottom)/2)*unit;
        const w = (right-left)*unit/2, h = (top-bottom)*unit/2;
        const bounds = box(x+dx*cos-dy*sin, y+dx*sin+dy*cos,
            w*Math.abs(cos)+h*Math.abs(sin), w*Math.abs(sin)+h*Math.abs(cos));
        return {x,y,angle,ox,oy,unit,bounds,path:outlines.get(path)};
    }

    function paint(ctx, run, color) {
        ctx.fillStyle = color;
        for (const g of run) {
            ctx.save();
            ctx.translate(g.x,g.y);
            ctx.rotate(g.angle);
            ctx.scale(g.unit,-g.unit);
            ctx.translate(-g.ox,-g.oy);
            ctx.fill(g.path);
            ctx.restore();
        }
    }

    function digits(value, x, y, alignLeft=false) {
        const chars = [...String(value)];
        const advance = chartGlyphs['0'][0]*fontSize/1000;
        const start = x + (1-(alignLeft ? 0 : chars.length))*advance/2;
        return chars.map((ch,i) => glyph(ch,start+i*advance,y));
    }

    function track(points) {
        points[0].s = 0;
        for (let i=1; i<points.length; i++) {
            points[i].s = points[i-1].s + distance(points[i],points[i-1]);
        }
        const length = points.at(-1).s;
        function at(s) {
            if (s<=0) return points[0];
            if (s>=length) return points.at(-1);
            let a = 0, b = points.length-1;
            while (b-a>1) {
                const mid = (a+b)>>1;
                if (points[mid].s<s) a = mid;
                else b = mid;
            }
            const p = points[a], q = points[b];
            const t = (s-p.s)/(q.s-p.s);
            return {x:p.x+t*(q.x-p.x), y:p.y+t*(q.y-p.y)};
        }
        function tangent(s) {
            const a = at(s-4), b = at(s+4);
            return Math.atan2(b.y-a.y,b.x-a.x);
        }
        return {points,length,at,tangent};
    }

    // Follow the curve one glyph at a time, keeping a consistent reading
    // direction and a common baseline offset for all glyphs in the word.
    function typeset(spec, centre, offset) {
        const {path,text,month,side} = spec;
        const step = month ? 11.5 : fontSize+0.25;
        const span = step*text.length;
        if (centre<span/2+3 || centre>path.length-span/2-3) return [];
        const angle = path.tangent(centre);
        const vertical = month || spec.end || spec.body==='Venus' ||
            Math.abs(Math.cos(angle))<=0.5;
        const reverse = !vertical && Math.cos(angle)<0;
        let shift = offset;
        if (shift==null) {
            const sign = side ? side*(reverse ? -1 : 1) : 1;
            // Distance from the centre of the font cell to the nearest
            // stroke of this word, projected onto the curve normal.
            const ink = Math.max(...[...text].map(ch=>{
                const [advance,left,bottom,right,top] = chartGlyphs[ch];
                if (vertical) return sign>0 ? advance/2-left : right-advance/2;
                return sign>0 ? 375-bottom : top-375;
            }));
            shift = sign*(2+spec.weight/2+ink*fontSize/1000);
        }
        const run = [];
        for (let i=0; i<text.length; i++) {
            const s = centre+((i+0.5)*step-span/2)*(reverse ? -1 : 1);
            const p = path.at(s);
            const a = path.tangent(s)-(reverse ? Math.PI : 0);
            const rotation = a-(vertical ? Math.PI/2 : 0);
            if (!month && Math.abs(rotation)>Math.PI*0.40) return [];
            const g = glyph(text[i],p.x+shift*Math.sin(a),p.y-shift*Math.cos(a),rotation,month);
            if (i && distance(run.at(-1),g)<step*0.82) return [];
            run.push(g);
        }
        return run;
    }

    function monthName(index, points) {
        const path = track(points);
        const middle = (points.length-1)/2;
        const s = (points[Math.floor(middle)].s+points[Math.ceil(middle)].s)/2;
        const text = ['一','二','三','四','五','六','七','八','九','十','十一','十二'][index]+'月';
        return typeset({path,text,month:true},s,0);
    }

    // Curves consist of consecutive daily rows. Test only the short section
    // at a glyph's height, including crossings between samples.
    function crosses(path, b, dy, gap=0) {
        const p = path.points;
        if (b.y0-gap>p.at(-1).y || b.y1+gap<p[0].y) return false;
        const from = Math.max(0, Math.floor((b.y0-gap-p[0].y)/dy));
        const to = Math.min(p.length-1, Math.ceil((b.y1+gap-p[0].y)/dy));
        for (let j=from; j<to; j++) {
            if (Math.max(p[j].x,p[j+1].x)>=b.x0-gap &&
                Math.min(p[j].x,p[j+1].x)<=b.x1+gap) return true;
        }
        return false;
    }

    function slots(spec) {
        const {length} = spec.path;
        const word = spec.text.length*(fontSize+0.25);
        const separation = spec.planet ? Math.max(180,4*word) : Math.max(240,6*word);
        let count = 1;
        if (!spec.end) {
            if (spec.planet && length>=400) {
                count = Math.min(4,Math.floor(length/Math.max(300,separation))+1);
            } else if (length>=Math.max(650,12*word)) count = 2;
        }
        return Array.from({length:count},(_,i)=>{
            const target = spec.end ? (spec.end==='top'?0.1:0.9) : (i+0.5)/count;
            let lo = Math.max(0.08,i/count+0.04);
            let hi = Math.min(0.92,(i+1)/count-0.04);
            if (spec.end==='top') hi = 0.6;
            if (spec.end==='bottom') lo = 0.4;
            const n = spec.lowerTransit ? 208 : 48;
            const options = Array.from({length:n+1},(_,k)=>lo+(hi-lo)*k/n);
            options.sort((a,b)=>Math.abs(a-target)-Math.abs(b-target));
            return {options,target,separation};
        });
    }

    function annotate(ctx, geo, specs, moons, ticks, twilight) {
        const {x,top,bottom,dy,atEdge} = geo;
        const taken = [];
        const order = s=>s.end ? 0 : s.planet ? 1 : 2;
        specs.sort((a,b)=>order(a)-order(b) || a.path.length-b.path.length);

        function inside(b, spec) {
            if (b.y0<top+dy || b.y1>bottom-dy) return false;
            if (!spec.lowerTransit && b.x0<x(ticks.length ? 0.5 : 0.06) &&
                b.x1>x(ticks.length ? -0.2 : -0.06)) return false;
            for (const yy of [b.y0,b.y1]) {
                if (b.x0<atEdge(-1,yy)+3 || b.x1>atEdge(1,yy)-3) return false;
            }
            if (spec.outer && twilight.some(t=>crosses(t,b,dy,9))) return false;
            return !taken.some(other=>hits(b,other,1.6));
        }

        for (const spec of specs) {
            const centres = [];
            for (const {options,target,separation} of slots(spec)) {
                let best;
                const offsets = spec.lowerTransit ? [spec.offset,Math.sign(spec.offset)*12] : [spec.offset];
                for (const offset of offsets) {
                    for (const f of options) {
                        const s = f*spec.path.length;
                        if (centres.some(c=>Math.abs(c-s)<separation)) continue;
                        const run = typeset(spec,s,offset);
                        if (!run.length || !run.every(g=>inside(g.bounds,spec))) continue;
                        let score = Math.abs(f-target)+(offset===spec.offset?0:0.055);
                        for (const {bounds} of run) {
                            if (moons.some(m=>hits(bounds,m,1))) score += 10;
                            if (spec.lowerTransit && ticks.some(t=>hits(bounds,t,0.5))) score += 15;
                            if (specs.some(t=>t!==spec && crosses(t.path,bounds,dy))) score += 2;
                        }
                        if (!best || score<best.score) best = {score,run,s};
                        if (score<1) break;
                    }
                    if (best && best.score<1) break;
                }
                if (best) {
                    centres.push(best.s);
                    taken.push(...best.run.map(g=>g.bounds));
                    paint(ctx,best.run,spec.color);
                }
            }
        }
    }

    return {paint,digits,track,monthName,annotate,box,hits};
})();
