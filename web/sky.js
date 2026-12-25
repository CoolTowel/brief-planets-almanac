// Display only. Work on the one-minute grids from ephemeris.js.
// Preserve almanac/background.py's post-gamma lunar increment separately.
const Sky = (() => {
    const clamp = x => Math.min(1, Math.max(0, x));
    const gamma = x => 255 * clamp(x) ** (1 / 2.4);
    const width = 1440;

    function colors({sun, moon, fraction}) {
        // The red channel is zero at night, so only G and B need increments.
        const base = new Float32Array(sun.length*3);
        const delta = new Float32Array(sun.length*2);
        for (let i = 0; i < sun.length; i++) {
            if (sun[i] >= 0) {
                // In the 24-hour view, avoid white-on-white stellar tracks.
                base[3*i] = 60;
                base[3*i+1] = 76;
                base[3*i+2] = 94;
                continue;
            }
            const a = clamp(moon[i]/25);
            const b = clamp((sun[i]+18)/12);
            const light = 0.6 * fraction[i]**2 * a**3 * (10-15*a+6*a*a) * (1-b*b*(3-2*b));
            const twilight = 3 * clamp(sun[i]/18+1)**2;
            const g = 0.07227185 * twilight, blue = 0.01298303 + 0.22541454 * twilight;
            base[3*i+1] = gamma(g);
            base[3*i+2] = gamma(blue);
            // twilight_color(-12 degrees) is 1/3 of the linear hue.
            delta[2*i] = gamma(g + light*0.07227185/3) - base[3*i+1];
            delta[2*i+1] = gamma(blue + light*0.22541454/3) - base[3*i+2];
        }
        return {base, delta};
    }

    // PCHIP slopes for uniform night spacing, including the one-sided limits.
    function slopes(values) {
        const stride = 2*width;
        const m = new Float32Array(values.length);
        const edge = (a,b) => a === 0 ? 0 : a * Math.min(3, Math.max(0, (3-b/a)/2));
        for (let i = 0; i < values.length; i++) {
            const a = values[i]-values[i-stride], b = values[i+stride]-values[i];
            if (i < stride) m[i] = edge(b, values[i+2*stride]-values[i+stride]);
            else if (i >= values.length-stride) m[i] = edge(a, values[i-stride]-values[i-2*stride]);
            else if (a*b > 0) m[i] = 2*a*b/(a+b);
        }
        return m;
    }

    function interpolate(base, days, height) {
        const output = new Float32Array(height*width*3);
        for (let y = 0; y < height; y++) {
            const row = Math.min(days-1, Math.max(0, (y+0.5)*days/height-0.5));
            const start = Math.floor(row), s = row-start;
            const first = start*width*3, next = Math.min(start+1, days-1)*width*3;
            for (let x = 0; x < width*3; x++) {
                output[y*width*3+x] = (1-s)*base[first+x] + s*base[next+x];
            }
        }
        return output;
    }

    function raster(base, days, delta) {
        const image = document.createElement('canvas');
        image.width = width;
        image.height = delta ? days*17 : base.length/(width*3);
        const ctx = image.getContext('2d');
        const m = delta && slopes(delta);
        const line = ctx.createImageData(width, 1);
        const pixels = line.data;
        for (let y = 0; y < image.height; y++) {
            const row = Math.min(days-1, Math.max(0, (y+0.5)*days/image.height-0.5));
            const i = Math.floor(row), t = row-i, u = 1-t;
            const p = i*width*2, q = Math.min(i+1,days-1)*width*2;
            const baseHeight = base.length/(width*3);
            const by = Math.min(baseHeight-1, Math.max(0, (y+0.5)*baseHeight/image.height-0.5));
            const low = Math.floor(by);
            const high = Math.min(low+1, baseHeight-1);
            const w = by-low;
            for (let x = 0; x < width; x++) {
                for (let k = 0; k < 3; k++) {
                    const pos = 3*x+k;
                    let v = (1-w)*base[low*3*width+pos] + w*base[high*3*width+pos];
                    if (delta && k) {
                        const a = p+2*x+k-1, b = q+2*x+k-1;
                        v += u*u*((1+2*t)*delta[a]+t*m[a]) + t*t*((1+2*u)*delta[b]-u*m[b]);
                    }
                    pixels[4*x+k] = v;
                }
                pixels[4*x+3] = 255;
            }
            ctx.putImageData(line, 0, y);
        }
        return image;
    }

    return function buildSky(data) {
        const {base, delta} = colors(data);
        const days = data.c.days;
        const solar = interpolate(base, days, Math.floor(width*days/(14*24)));
        return [raster(solar, days), raster(solar, days, delta)];
    };
})();
