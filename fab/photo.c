/* Pictures of a chip. Only + - * / and comparisons, so that every machine gets the same pixels.
   gcc -O2 -ffp-contract=off -shared -fPIC photo.c -o photo.so */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t u64;
static inline u64 mix(u64 *s) { u64 z = (*s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
static inline float normal(u64 *s) { /* the sum of eight uniform numbers */ u64 a = mix(s), b = mix(s); int t = 0; for (int k = 0; k < 4; k++) { t += (int)(a >> (16 * k) & 65535) + (int)(b >> (16 * k) & 65535); } return (float)(t - 262140) * (float)(1.0 / 53509.0); }

/* rectangles (in pixels of the picture) with the share of every pixel that they cover; what lies on top of each other counts once */
void fill(float *m, int w, int h, const double *r, int n) {
    for (int i = 0; i < n; i++) {
        double x0 = r[4 * i], y0 = r[4 * i + 1], x1 = r[4 * i + 2], y1 = r[4 * i + 3];
        int a = x0 < 0 ? 0 : (int)x0, b = y0 < 0 ? 0 : (int)y0, c = (int)x1, d = (int)y1;
        if (c >= w) c = w - 1; if (d >= h) d = h - 1;
        for (int y = b; y <= d; y++) {
            double cy = (y + 1 < y1 ? y + 1 : y1) - (y > y0 ? y : y0); if (cy <= 0) continue;
            for (int x = a; x <= c; x++) { double cx = (x + 1 < x1 ? x + 1 : x1) - (x > x0 ? x : x0); if (cx <= 0) continue; float v = (float)(cx * cy); if (v > m[(size_t)y * w + x]) m[(size_t)y * w + x] = v; }
        }
    }
}
/* one kernel along both directions: k[0] in the middle, k[1..n] to both sides */
void blur(float *m, int w, int h, const float *k, int n) {
    float *t = malloc(sizeof(float) * (w > h ? w : h)); float *col = malloc(sizeof(float) * (size_t)w * h);
    for (int y = 0; y < h; y++) { float *r = m + (size_t)y * w; memcpy(t, r, sizeof(float) * w); for (int x = 0; x < w; x++) { float s = t[x] * k[0]; for (int i = 1; i <= n; i++) s += k[i] * (t[x - i < 0 ? 0 : x - i] + t[x + i >= w ? w - 1 : x + i]); r[x] = s; } }
    memcpy(col, m, sizeof(float) * (size_t)w * h);
    for (int y = 0; y < h; y++) { float *r = m + (size_t)y * w; const float *c = col + (size_t)y * w; for (int x = 0; x < w; x++) r[x] = c[x] * k[0]; for (int i = 1; i <= n; i++) { const float *u = col + (size_t)(y - i < 0 ? 0 : y - i) * w, *v = col + (size_t)(y + i >= h ? h - 1 : y + i) * w; for (int x = 0; x < w; x++) r[x] += k[i] * (u[x] + v[x]); } }
    free(t); free(col);
}
/* noise that is the same over a few pixels: grain */
void grain(float *m, int w, int h, u64 seed) { u64 s = seed; for (size_t i = 0; i < (size_t)w * h; i++) m[i] = normal(&s); }

/* One tile. The middle of the tile (after the lens) lies at (cx, cy) of the master picture; u is one pixel to the right, v one down.
   A lens pulls a point at distance r (in half diagonals) towards or away from the middle by 1 + bend r^2. */
void tile(const float *m, int w, int h, float *out, int tw, int th, double cx, double cy, double ux, double uy, double vx, double vy, double bend) {
    double mx = (tw - 1) / 2.0, my = (th - 1) / 2.0, rr = 1.0 / (mx * mx + my * my);
    for (int j = 0; j < th; j++) for (int i = 0; i < tw; i++) {
        double a = i - mx, b = j - my, f = 1 + bend * (a * a + b * b) * rr; a *= f; b *= f;
        double x = cx + a * ux + b * vx, y = cy + a * uy + b * vy;
        float v = 0.0f;
        if (x >= 0 && y >= 0 && x < w - 1 && y < h - 1) { int p = (int)x, q = (int)y; double s = x - p, t = y - q; const float *z = m + (size_t)q * w + p; v = (float)((z[0] * (1 - s) + z[1] * s) * (1 - t) + (z[w] * (1 - s) + z[w + 1] * s) * t); }
        else v = -1.0f;
        out[(size_t)j * tw + i] = v;
    }
}
/* light that is not even, noise, 8 bits */
void expose(const float *in, uint8_t *out, int tw, int th, double gain, double offset, double gx, double gy, double corner, double noise, u64 seed) {
    u64 s = seed; double mx = (tw - 1) / 2.0, my = (th - 1) / 2.0, rr = 1.0 / (mx * mx + my * my);
    for (int j = 0; j < th; j++) for (int i = 0; i < tw; i++) {
        double a = (i - mx) / mx, b = (j - my) / my, d = ((i - mx) * (i - mx) + (j - my) * (j - my)) * rr;
        double v = in[(size_t)j * tw + i] * gain * (1 + gx * a + gy * b - corner * d) + offset + noise * normal(&s);
        out[(size_t)j * tw + i] = v <= 0 ? 0 : v >= 255 ? 255 : (uint8_t)(v + 0.5);
    }
}
