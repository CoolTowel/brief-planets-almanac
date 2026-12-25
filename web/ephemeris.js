// Companion engine: astronomy-engine@2.1.19 (MIT, notice in the file)
// https://cdn.jsdelivr.net/npm/astronomy-engine@2.1.19/astronomy.browser.min.js
// SHA-256 f41139a87941ea017ab902b954c9389fa27ea72083d7fab4971756d7769d14e6
const Ephemeris = (() => {
    const A = Astronomy;
    const planets = {
        Mercury: ['水星', '#48DBD0'], Venus: ['金星', '#FFE24A'],
        Mars: ['火星', '#FF6375'], Jupiter: ['木星', '#B77AF2'],
        Saturn: ['土星', '#D68A45'], Uranus: ['天王星', '#A6EB65'],
        Neptune: ['海王星', '#679FFF']
    };
    // J2000, hours and degrees, nominal distance 1000 ly (almanac/stars.py).
    const stars = {
        Star1: ['心宿二', 16 + 29/60 + 24.45970/3600, -(26 + 25/60 + 55.2094/3600)],
        Star2: ['角宿一', 13 + 25/60 + 11.57937/3600, -(11 + 9/60 + 40.7501/3600)],
        Star3: ['轩辕十四', 10 + 8/60 + 22.31099/3600, 11 + 58/60 + 1.9516/3600],
        Star4: ['昴宿', 3 + 46/60 + 24.2/3600, 24 + 6/60 + 50/3600]
    };
    const dayMs = 86400000;
    const missing = -999;
    const valid = x => x >= -12 && x < 12;
    const time = ut => new A.AstroTime(ut);

    // Use a UTC calendar as a wall-clock scale. Never use the browser's zone.
    function context({year, lat, lon, local, name}) {
        if (!Number.isInteger(year) || year < 2 || year > 9998 ||
            !Number.isFinite(lat) || Math.abs(lat) > 90 ||
            !Number.isFinite(lon) || Math.abs(lon) > 180) {
            throw new RangeError('请检查年份、纬度和经度。');
        }
        const january = y => new Date(String(y).padStart(4, '0') + '-01-01T12:00:00Z');
        const start = january(year);
        const days = (january(year + 1) - start) / dayMs;
        const offset = local ? lon / 15 : 8;
        const origin = new A.AstroTime(start).ut - offset / 24;
        const date = i => new Date(start.getTime() + i * dayMs);
        const observer = new A.Observer(lat, lon, 0);
        return Object.freeze({name, year, lat, lon, local, offset, origin, days, date, observer});
    }

    // Zero-based night rows. Hours relative to midnight, [-12,12), missing = -999.
    function events(c, i) {
        const noon = time(c.origin + i);
        const hour = t => {
            const h = t ? (t.ut - noon.ut) * 24 - 12 : missing;
            return valid(h) ? h : missing;
        };
        const row = {rise: {}, set: {}, transit: {}, twilight: {}};
        for (const body of ['Sun', 'Moon', ...Object.keys(planets), ...Object.keys(stars)]) {
            row.rise[body] = hour(A.SearchRiseSet(body, c.observer, 1, noon, 1));
            row.set[body] = hour(A.SearchRiseSet(body, c.observer, -1, noon, 1));
            if (!['Sun', 'Moon', 'Mercury', 'Venus'].includes(body)) {
                row.transit[body] = hour(A.SearchHourAngle(body, c.observer, 0, noon, 1).time);
            }
        }
        row.twilight.Dusk = hour(A.SearchAltitude('Sun', c.observer, -1, noon, 1, -18));
        row.twilight.Dawn = hour(A.SearchAltitude('Sun', c.observer, 1, noon, 1, -18));
        row.eot = 12 - A.HourAngle('Sun', time(c.origin + i + 0.5), c.observer);
        return row;
    }

    function altitude(c, body, t) {
        const eq = A.Equator(body, t, c.observer, true, false);
        return A.Horizon(t, c.observer, eq.ra, eq.dec).altitude;
    }

    // Same not-a-knot cubic spline as compute_sun_alts. Solve for second
    // derivatives at interior knots, eliminating both endpoint unknowns.
    function restoreSun(c, sun) {
        const n = sun.length / 3;
        const x = i => Math.min(i * 3, sun.length - 1);
        const y = new Float64Array(n + 1);
        const m = new Float64Array(n + 1);
        const upper = new Float64Array(n + 1);
        for (let i = 0; i <= n; i++) y[i] = Math.sin(sun[x(i)] * Math.PI / 180);
        for (let i = 1; i < n; i++) {
            const a = x(i) - x(i-1), b = x(i+1) - x(i);
            let left = a, mid = 2*(a+b), right = b;
            if (i === 1) {
                mid += a*(1+a/b);
                right -= a*a/b;
            }
            if (i === n-1) {
                mid += b*(1+b/a);
                left -= b*b/a;
            }
            const rhs = 6*((y[i+1]-y[i])/b - (y[i]-y[i-1])/a);
            const pivot = mid - left*upper[i-1];
            upper[i] = right / pivot;
            m[i] = (rhs - left*m[i-1]) / pivot;
        }
        for (let i = n-2; i > 0; i--) m[i] -= upper[i]*m[i+1];
        m[0] = 2*m[1] - m[2];
        m[n] = m[n-1] + (m[n-1]-m[n-2])*(x(n)-x(n-1))/3;
        for (let i = 0; i < n; i++) {
            const h = x(i+1) - x(i);
            for (let j = 1; j < h; j++) {
                const k = x(i) + j, b = j/h, a = 1-b;
                const sine = a*y[i] + b*y[i+1] +
                    ((a**3-a)*m[i] + (b**3-b)*m[i+1]) * h*h/6;
                const deg = Math.asin(Math.max(-1, Math.min(1, sine))) * 180/Math.PI;
                sun[k] = Math.abs(deg) > 85 ? altitude(c, 'Sun', time(c.origin + k/1440)) : deg;
            }
        }
    }

    // Angle convention and constant from almanac/moon_symbol.py.
    const radians = deg => ((deg % 360 + 360) % 360) / 180 * 3.1415926;
    function positionAngle(from, to) {
        const diff = radians(to.ra*15) - radians(from.ra*15);
        const a = radians(from.dec), b = radians(to.dec);
        return Math.atan2(Math.sin(diff)*Math.cos(b),
            Math.sin(b)*Math.cos(a) - Math.cos(b)*Math.sin(a)*Math.cos(diff));
    }

    function symbol(c, event, t, phase, special) {
        const eq = body => A.Equator(body, t, c.observer, true, false);
        const angle = positionAngle(eq('Moon'), eq('Sun'));
        let pole = 0;
        if (special && phase !== 0) {
            const v = A.GeoVector('Moon', t, false);
            const axis = A.RotationAxis('Moon', t).north;
            const component = k => v[k] + axis[k] * 0.0000116138;
            const north = new A.Vector(component('x'), component('y'), component('z'), t);
            pole = positionAngle(A.EquatorFromVector(v), A.EquatorFromVector(north));
        }
        return {...event, phase, special, angle, pole};
    }

    // Match quarters by circular phase error on adjacent events, including
    // neighbours outside the year. Suppression uses local calendar dates.
    function moonSymbols(c, rows) {
        const quarters = [];
        for (let q = A.SearchMoonQuarter(time(c.origin)); q.time.ut < c.origin+c.days;
            q = A.NextMoonQuarter(q)) quarters.push(q);
        const symbols = [];
        for (const key of ['rise', 'set']) {
            const list = [];
            rows.forEach((row, i) => {
                const h = row[key].Moon;
                if (valid(h)) list.push({i, h, t: time(c.origin+i+(h+12)/24), key});
            });
            if (!list.length) continue;
            const hidden = new Set(), marked = new Set();
            const outside = sign => {
                const boundary = time(c.origin + (sign > 0 ? c.days : 0));
                const t = A.SearchRiseSet('Moon', c.observer, key === 'rise' ? 1 : -1,
                    boundary, sign*c.days);
                return t && {t};
            };
            for (const q of quarters) {
                const target = q.quarter*90;
                const before = list.findLast(e => e.t.ut <= q.time.ut) || outside(-1);
                const after = list.find(e => e.t.ut >= q.time.ut) || outside(1);
                const error = e => Math.abs((A.MoonPhase(e.t)-target+540)%360-180);
                const best = [before, after].filter(Boolean).sort((a,b) => error(a)-error(b))[0];
                if (!best) continue;
                if (q.quarter % 2 === 0) {
                    const day = Math.floor(best.t.ut - c.origin + 0.5);
                    const step = (target === 180) === (key === 'rise') ? -1 : 1;
                    hidden.add(day+step);
                    hidden.add(day+2*step);
                }
                if (best.i !== undefined) {
                    marked.add(best);
                    symbols.push(symbol(c, best, q.time, target, true));
                }
            }
            for (const e of list) {
                if (!marked.has(e) && !hidden.has(e.i + Number(e.h >= 0))) {
                    symbols.push(symbol(c, e, e.t, A.MoonPhase(e.t), false));
                }
            }
        }
        return symbols;
    }

    // Yield periodically even from file:// where local Worker imports are blocked.
    // Progress callback receives a fraction and a Chinese description.
    async function calculate(c, progress) {
        for (const [id, [,ra,dec]] of Object.entries(stars)) A.DefineStar(id, ra, dec, 1000);
        A.DefineStar('Star8', 0, 0, 1000);
        const raOffset = A.HourAngle('Star8', time(c.origin-0.5), c.observer);
        let last = performance.now();
        async function update(fraction, label) {
            if (performance.now()-last < 24) return;
            progress(fraction, label);
            await new Promise(resolve => setTimeout(resolve, 0));
            last = performance.now();
        }
        const rows = [];
        for (let i = 0; i < c.days; i++) {
            rows.push(events(c, i));
            await update(0.25*i/c.days, '计算出没与上中天');
        }
        const moons = moonSymbols(c, rows);
        const count = c.days*1440;
        const sun = new Float64Array(count);
        const moon = new Float64Array(count);
        const fraction = new Float64Array(count);
        for (let k = 0; k < count; k += 3) {
            sun[k] = altitude(c, 'Sun', time(c.origin+k/1440));
            if (k % 768 === 0) await update(0.25 + 0.35*k/count, '绘制晨昏蒙影');
        }
        sun[count-1] = altitude(c, 'Sun', time(c.origin+(count-1)/1440));
        restoreSun(c, sun);
        for (let k = 0, prev = 0; ; prev = k, k = Math.min(k+5, count-1)) {
            const t = time(c.origin+k/1440);
            moon[k] = altitude(c, 'Moon', t);
            fraction[k] = A.Illumination('Moon', t).phase_fraction;
            for (let j = prev+1; j < k; j++) {
                const s = (j-prev)/(k-prev);
                moon[j] = moon[prev] + s*(moon[k]-moon[prev]);
                fraction[j] = fraction[prev] + s*(fraction[k]-fraction[prev]);
            }
            if (k === count-1) break;
            if (k % 640 === 0) await update(0.6 + 0.39*k/count, '计算月光与月相');
        }
        return {c, rows, moons, raOffset, sun, moon, fraction};
    }
    return {context, calculate, planets, stars, valid, radians};
})();
