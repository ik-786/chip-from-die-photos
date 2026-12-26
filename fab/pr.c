/* Placement of cells in rows and wiring on a grid with two or three metals.  gcc -O2 -shared -fPIC pr.c -o pr.so
   Integers and comparisons only where it matters: the same input gives the same chip on every machine. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t u64;
static u64 seed_;
static u64 rnd(void) { seed_ ^= seed_ << 13; seed_ ^= seed_ >> 7; seed_ ^= seed_ << 17; return seed_; }
static int below(int n) { return (int)((rnd() >> 11) % (u64)n); }

/* ---- placement: rows of cells next to each other, the sum of the half perimeters of the nets as small as possible ---- */

typedef struct { int cells, nets, rows, pitch, room, pins; const int *width, *pin_cell, *pin_net, *pin_dx, *pin_dy; } P;
static const P *p_;
static int *row_, *x_, *first_, *of_cell_, *len_, **order_;       /* order_[row][k] = cell */
static int *net_first_, *net_pin_, *mark_, turn_;
static int64_t *net_cost_;
static const int *fix_x_, *fix_y_;                                  /* pins of the pads: cell = -1 - k */

static int64_t span(int n) {
    int lx = 1 << 30, hx = -(1 << 30), ly = lx, hy = hx;
    for (int i = net_first_[n]; i < net_first_[n + 1]; i++) {
        int q = net_pin_[i], c = p_->pin_cell[q], x, y;
        if (c < 0) { x = fix_x_[-1 - c]; y = fix_y_[-1 - c]; }
        else { x = x_[c] + p_->pin_dx[q]; y = row_[c] * p_->pitch + p_->pin_dy[q]; }
        if (x < lx) lx = x; if (x > hx) hx = x; if (y < ly) ly = y; if (y > hy) hy = y;
    }
    return hx < lx ? 0 : (int64_t)(hx - lx) + (hy - ly);
}
static void pack(int r) { int x = 0; for (int k = 0; k < len_[r]; k++) { int c = order_[r][k]; x_[c] = x; row_[c] = r; x += p_->width[c]; } }
static int64_t touched(int r, int64_t *sum, int set) {               /* nets of the cells of a row */
    int64_t s = 0;
    for (int k = 0; k < len_[r]; k++) {
        int c = order_[r][k];
        for (int i = first_[c]; i < first_[c + 1]; i++) {
            int n = p_->pin_net[of_cell_[i]];
            if (mark_[n] == turn_) continue;
            mark_[n] = turn_;
            int64_t now = span(n);
            s += now - net_cost_[n];
            if (set) net_cost_[n] = now;
        }
    }
    *sum += s;
    return s;
}
static int full(int r) { int w = 0; for (int k = 0; k < len_[r]; k++) w += p_->width[order_[r][k]]; return w; }

int64_t place(int cells, int nets, int rows, int pitch, int room, int pins, const int *width, const int *pin_cell, const int *pin_net,
              const int *pin_dx, const int *pin_dy, const int *fix_x, const int *fix_y, u64 seed, int64_t moves, double hot, double cold, int *row, int *x) {
    P p = {cells, nets, rows, pitch, room, pins, width, pin_cell, pin_net, pin_dx, pin_dy};
    p_ = &p; row_ = row; x_ = x; fix_x_ = fix_x; fix_y_ = fix_y; seed_ = seed * 2 + 1; for (int i = 0; i < 20; i++) rnd();
    first_ = calloc(cells + 1, sizeof(int)); of_cell_ = calloc(pins, sizeof(int)); len_ = calloc(rows, sizeof(int)); order_ = calloc(rows, sizeof(int *));
    net_first_ = calloc(nets + 1, sizeof(int)); net_pin_ = calloc(pins, sizeof(int)); mark_ = calloc(nets, sizeof(int)); net_cost_ = calloc(nets, sizeof(int64_t));
    turn_ = 0;
    for (int i = 0; i < pins; i++) { if (pin_cell[i] >= 0) first_[pin_cell[i] + 1]++; net_first_[pin_net[i] + 1]++; }
    for (int i = 0; i < cells; i++) first_[i + 1] += first_[i];
    for (int i = 0; i < nets; i++) net_first_[i + 1] += net_first_[i];
    int *a = calloc(cells + 1, sizeof(int)), *b = calloc(nets + 1, sizeof(int));
    for (int i = 0; i < pins; i++) { if (pin_cell[i] >= 0) { int c = pin_cell[i]; of_cell_[first_[c] + a[c]++] = i; } int n = pin_net[i]; net_pin_[net_first_[n] + b[n]++] = i; }
    for (int r = 0; r < rows; r++) order_[r] = calloc(cells, sizeof(int));
    int *perm = calloc(cells, sizeof(int));
    for (int i = 0; i < cells; i++) perm[i] = i;
    for (int i = cells - 1; i > 0; i--) { int j = below(i + 1), t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
    for (int i = 0, r = 0; i < cells; i++) { int c = perm[i], tries = 0; while (full(r) + width[c] > room && tries++ < rows) r = (r + 1) % rows; order_[r][len_[r]++] = c; r = (r + 1) % rows; }
    for (int r = 0; r < rows; r++) pack(r);
    int64_t cost = 0;
    for (int n = 0; n < nets; n++) cost += net_cost_[n] = span(n);
    double heat = hot, cool = 1.0; { double q = cold / hot; int64_t n = moves / 1000; /* cool = q ** (1 / n) by bisection */ double lo = 0, hi = 1; for (int k = 0; k < 60; k++) { double m = (lo + hi) / 2, v = 1; int64_t e = n; double base = m; while (e) { if (e & 1) v *= base; base *= base; e >>= 1; } if (v < q) lo = m; else hi = m; } cool = lo; }
    for (int64_t m = 0; m < moves; m++) {
        if (m % 1000 == 999) heat *= cool;
        int r1 = below(rows), r2 = below(3) ? r1 + below(5) - 2 : below(rows);
        if (r2 < 0 || r2 >= rows || !len_[r1]) continue;
        int i = below(len_[r1]), c = order_[r1][i], swap = len_[r2] && below(2), j = below(len_[r2] + !swap), d = swap ? order_[r2][j] : -1;
        if (c == d) continue;
        if (r1 != r2) { if (full(r2) + width[c] - (swap ? width[d] : 0) > room || (swap && full(r1) + width[d] - width[c] > room)) continue; }
        int *o1 = order_[r1], *o2 = order_[r2];
        if (swap) { o1[i] = d; o2[j] = c; }
        else {
            memmove(o1 + i, o1 + i + 1, (len_[r1] - i - 1) * sizeof(int)); len_[r1]--;
            if (j > len_[r2]) j = len_[r2];
            memmove(o2 + j + 1, o2 + j, (len_[r2] - j) * sizeof(int)); o2[j] = c; len_[r2]++;
        }
        pack(r1); if (r2 != r1) pack(r2);
        int64_t change = 0; turn_++; touched(r1, &change, 0); if (r2 != r1) touched(r2, &change, 0);
        int keep = change <= 0;
        if (!keep) { double z = (double)change / heat, u = (double)(rnd() >> 11) * 0x1p-53, e = 1; /* exp(-z) without libm */ if (z < 40) { double t = 1, y = z / 64; e = 0; for (int k = 0; k < 9; k++) { e += t; t *= -y / (k + 1); } for (int k = 0; k < 6; k++) e *= e; } else e = 0; keep = u < e; }
        if (keep) { int64_t s = 0; turn_++; touched(r1, &s, 1); if (r2 != r1) touched(r2, &s, 1); cost += change; }
        else {
            if (swap) { o1[i] = c; o2[j] = d; }
            else { memmove(o2 + j, o2 + j + 1, (len_[r2] - j - 1) * sizeof(int)); len_[r2]--; memmove(o1 + i + 1, o1 + i, (len_[r1] - i) * sizeof(int)); o1[i] = c; len_[r1]++; }
            pack(r1); if (r2 != r1) pack(r2);
        }
    }
    for (int r = 0; r < rows; r++) free(order_[r]);
    free(order_); free(first_); free(of_cell_); free(len_); free(net_first_); free(net_pin_); free(mark_); free(net_cost_); free(a); free(b); free(perm);
    return cost;
}

/* ---- wiring: every net grows as a tree; points that several nets want cost more and more --------------------------------- */

typedef struct { int32_t cost; int32_t node; } H;
static H *heap_; static int heap_n;
static void push(int32_t cost, int32_t node) { int i = heap_n++; while (i) { int q = (i - 1) / 2; if (heap_[q].cost < cost || (heap_[q].cost == cost && heap_[q].node <= node)) break; heap_[i] = heap_[q]; i = q; } heap_[i].cost = cost; heap_[i].node = node; }
static H pop(void) { H top = heap_[0], last = heap_[--heap_n]; int i = 0; for (;;) { int l = 2 * i + 1; if (l >= heap_n) break; if (l + 1 < heap_n && (heap_[l + 1].cost < heap_[l].cost || (heap_[l + 1].cost == heap_[l].cost && heap_[l + 1].node < heap_[l].node))) l++; if (last.cost < heap_[l].cost || (last.cost == heap_[l].cost && last.node <= heap_[l].node)) break; heap_[i] = heap_[l]; i = l; } if (heap_n) heap_[i] = last; return top; }

/* owner: net that a point belongs to from the beginning, -1 free, -2 closed.  novia: no via between this metal and the next one here.
   terms: points of every terminal of every net.  step[layer][0 along x, 1 along y].  out: from, to of every piece of wire; returns how many, or -points in conflict */
int route(int w, int h, int layers, const int *owner, const uint8_t *novia, int nets, const int *net_term, const int *term_first, const int *term_node,
          const int *step, int via, int rounds, int *out_net, int *out_a, int *out_b, int most) {
    int n = w * h * layers, plane = w * h, made = 0, over = 0;
    int *use = calloc(n, sizeof(int)), *hist = calloc(n, sizeof(int)), *dist = malloc(n * sizeof(int)), *back = malloc(n * sizeof(int)), *seen = calloc(n, sizeof(int)), *goal = calloc(n, sizeof(int));
    int *cnt = calloc(nets, sizeof(int)); int **pa = calloc(nets, sizeof(int *)), **pb = calloc(nets, sizeof(int *)); int *cap = calloc(nets, sizeof(int));
    int *tree = malloc(n * sizeof(int)), *in = calloc(n, sizeof(int)); int stamp = 0, tstamp = 0;
    int **nodes = calloc(nets, sizeof(int *)), *nn = calloc(nets, sizeof(int));
    heap_ = malloc((size_t)n * 8 * sizeof(H));
    int press = 40;
    for (int round = 0; round < rounds; round++) {
        for (int net = 0; net < nets; net++) {
            int terms = net_term[net + 1] - net_term[net];
            if (terms < 2) continue;
            int bad = round == 0;
            for (int i = 0; i < nn[net] && !bad; i++) if (use[nodes[net][i]] > 1) bad = 1;
            if (!bad) continue;
            for (int i = 0; i < nn[net]; i++) use[nodes[net][i]]--;
            cnt[net] = 0; nn[net] = 0;
            int nt = 0; tstamp++;
            int left = terms - 1, t0 = net_term[net];
            uint8_t *done = calloc(terms, 1); done[0] = 1;
            for (int i = term_first[t0]; i < term_first[t0 + 1]; i++) { int q = term_node[i]; if (in[q] != tstamp) { in[q] = tstamp; tree[nt++] = q; } }
            while (left > 0) {
                stamp++; heap_n = 0;
                for (int k = 0; k < terms; k++) if (!done[k]) for (int i = term_first[t0 + k]; i < term_first[t0 + k + 1]; i++) goal[term_node[i]] = -(stamp);
                for (int i = 0; i < nt; i++) { int q = tree[i]; seen[q] = stamp; dist[q] = 0; back[q] = -1; push(0, q); }
                int hit = -1;
                while (heap_n) {
                    H top = pop(); int q = top.node;
                    if (top.cost > dist[q]) continue;
                    if (goal[q] == -(stamp)) { hit = q; break; }
                    int l = q / plane, y = (q % plane) / w, x = q % w;
                    for (int d = 0; d < 6; d++) {
                        int s, c;
                        if (d == 0) { if (x + 1 >= w) continue; s = q + 1; c = step[2 * l]; }
                        else if (d == 1) { if (!x) continue; s = q - 1; c = step[2 * l]; }
                        else if (d == 2) { if (y + 1 >= h) continue; s = q + w; c = step[2 * l + 1]; }
                        else if (d == 3) { if (!y) continue; s = q - w; c = step[2 * l + 1]; }
                        else if (d == 4) { if (l + 1 >= layers || novia[q]) continue; s = q + plane; c = via; }
                        else { if (!l || novia[q - plane]) continue; s = q - plane; c = via; }
                        if (c <= 0 || (owner[s] != -1 && owner[s] != net)) continue;
                        int64_t e = (int64_t)dist[q] + (owner[s] == net ? 1 : c * (100 + hist[s]) / 100 + (int64_t)use[s] * press);
                        if (e > 1000000000) e = 1000000000;
                        if (seen[s] != stamp || e < dist[s]) { seen[s] = stamp; dist[s] = (int)e; back[s] = q; push((int)e, s); }
                    }
                }
                if (hit < 0) { free(done); made = -1000000 - net; goto end; }
                for (int k = 0; k < terms; k++) if (!done[k]) for (int i = term_first[t0 + k]; i < term_first[t0 + k + 1]; i++) if (term_node[i] == hit) { done[k] = 1; left--; for (int z = term_first[t0 + k]; z < term_first[t0 + k + 1]; z++) if (in[term_node[z]] != tstamp) { in[term_node[z]] = tstamp; tree[nt++] = term_node[z]; } break; }
                for (int q = hit; back[q] >= 0; q = back[q]) {
                    if (cnt[net] == cap[net]) { cap[net] = cap[net] * 2 + 64; pa[net] = realloc(pa[net], cap[net] * sizeof(int)); pb[net] = realloc(pb[net], cap[net] * sizeof(int)); }
                    pa[net][cnt[net]] = back[q]; pb[net][cnt[net]++] = q;
                    if (in[q] != tstamp) { in[q] = tstamp; tree[nt++] = q; }
                }
            }
            free(done);
            nodes[net] = realloc(nodes[net], (nt + 1) * sizeof(int));
            /* only points on a wire count, not the whole terminal */
            stamp++;
            for (int i = 0; i < cnt[net]; i++) for (int k = 0; k < 2; k++) { int q = k ? pa[net][i] : pb[net][i]; if (seen[q] != stamp) { seen[q] = stamp; if (owner[q] != net) { nodes[net][nn[net]++] = q; use[q]++; } } }
        }
        over = 0;
        for (int q = 0; q < n; q++) if (use[q] > 1) { over++; hist[q] += 60; }
        if (!over) break;
        press = press + press / 3 + 1; if (press > 1000000) press = 1000000;
    }
    if (over) made = -over;
    else for (int net = 0; net < nets; net++) for (int i = 0; i < cnt[net] && made < most; i++) { out_net[made] = net; out_a[made] = pa[net][i]; out_b[made++] = pb[net][i]; }
end:
    for (int i = 0; i < nets; i++) { free(pa[i]); free(pb[i]); free(nodes[i]); }
    free(use); free(hist); free(dist); free(back); free(seen); free(goal); free(cnt); free(pa); free(pb); free(cap); free(tree); free(in); free(nodes); free(nn); free(heap_);
    return made;
}
