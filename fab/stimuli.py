"""What is done with every chip: one row of inputs per pulse of the clock. The first two rows reset it."""

from __future__ import annotations

import random


def _rows(n: int, seed, f) -> list[dict[str, int]]:
    r = random.Random(f"stimulus {seed}")
    return [{"rst": int(k < 2), **f(k, r)} for k in range(n)]


def counter(seed, n=260):
    def f(k, r):
        phase = k // 40 % 4
        return dict(
            up=int(phase in (0, 3) and r.random() < 0.95),
            down=int(phase in (1, 3) and r.random() < 0.9),
            load=int(r.random() < 0.06),
            d=r.randrange(16),
        )

    return _rows(n, seed, f)


def uart(seed, n=420):
    return _rows(n, seed, lambda k, r: dict(send=int(r.random() < 0.3), data=r.randrange(256)))


def lock(seed, n=420):
    r, rows, code = random.Random(f"stimulus {seed}"), [], [4, 1, 8, 2, 2]
    while len(rows) < n:
        rows += [(1, 0)] * 2
        for _ in range(r.randrange(5, 9)):
            word = list(code) if r.random() < 0.55 else [1 << r.randrange(4) for _ in range(5)]
            if r.random() < 0.15:
                word[r.randrange(5)] = 1 << r.randrange(4)
            for k in word:
                rows += [(0, k)] * r.randrange(1, 3) + [(0, 0)] * r.randrange(1, 3)
            rows += [(0, 0)] * r.randrange(4)
    return [dict(rst=a, key=k, shut=int(r.random() < 0.25)) for a, k in rows[:n]]


def dice(seed, n=300):
    return _rows(n, seed, lambda k, r: dict(roll=int(k // 7 % 3 != 2 or r.random() < 0.2)))


def crc(seed, n=420):
    """Messages with their check bits, some of them damaged"""
    r, bits = random.Random(f"stimulus {seed}"), []
    while len(bits) < n:
        c, word = 0xFFFF, [r.randrange(2) for _ in range(r.randrange(20, 34))]
        for b in word:
            c = (c << 1 ^ (0x1021 if (c >> 15) ^ b else 0)) & 0xFFFF
        word += [~c >> k & 1 for k in range(15, -1, -1)]
        if r.random() < 0.3:
            word[r.randrange(len(word))] ^= 1
        bits += [(b, 0) for b in word] + [(0, 0)] * 2 + [(0, 1)]
        bits[-3:-1] = [(None, 0)] * 2
    return [
        dict(rst=int(k < 2), valid=int(b is not None), bit_in=b or 0, clear=c, show=r.randrange(4))
        for k, (b, c) in enumerate([(None, 0)] * 2 + bits[: n - 2])
    ]


def stopwatch(seed, n=1500):
    return _rows(n, seed, lambda k, r: dict(go=int(r.random() < 0.97), lap=int(r.random() < 0.03)))


def traffic(seed, n=500):
    return _rows(
        n,
        seed,
        lambda k, r: dict(car=int(k // 60 % 2 and r.random() < 0.6), walk=int(r.random() < 0.04), night=int(k // 100 % 3 == 2)),
    )


def gcd(seed, n=420):
    def f(k, r):
        g = r.randrange(1, 12)
        return dict(start=int(k % 24 == 3), a=g * r.randrange(1, 127 // g + 1), b=g * r.randrange(1, 127 // g + 1))

    return _rows(n, seed, f)


def multiply(seed, n=600):
    return _rows(
        n,
        seed,
        lambda k, r: dict(start=int(r.random() < 0.4), clear=int(r.random() < 0.04), a=r.randrange(64), b=r.randrange(64)),
    )


def cpu(seed, n=420):
    return _rows(n, seed, lambda k, r: {"run": int(r.random() < 0.93), "in": r.randrange(16)})


def morse(seed, n=460):
    return _rows(n, seed, lambda k, r: dict(key=int(r.random() < 0.04), slow=int(k // 150 % 2 and r.random() < 0.8)))


def cipher(seed, n=300):
    return _rows(
        n, seed, lambda k, r: dict(feed=int(k % 130 < 14), key=r.randrange(2), run=int(r.random() < 0.85), plain=r.randrange(4))
    )


def sorter(seed, n=300):
    def f(k, r):
        return dict(push=int(r.random() < 0.35), d=min(r.randrange(16), r.randrange(16)), pick=r.randrange(4))

    rows = _rows(n, seed, f)
    for k in range(0, n, 37):
        rows[k]["rst"] = 1
    return rows


def elevator(seed, n=420):
    return _rows(n, seed, lambda k, r: dict(call=1 << r.randrange(4) if r.random() < 0.09 else 0, hold=int(r.random() < 0.08)))


def nim(seed, n=420):
    def f(k, r):
        t = k % 21
        return dict(
            deal=int(t == 2),
            a=r.randrange(8),
            b=r.randrange(8),
            c=r.randrange(8),
            move=int(t > 3 and r.random() < 0.5),
            heap=r.randrange(4),
            take=min(r.randrange(1, 8), r.randrange(8)),
        )

    return _rows(n, seed, f)


def root(seed, n=560):
    return _rows(n, seed, lambda k, r: dict(start=int(k % 8 == 3), n=r.randrange(1024)))


def sine(seed, n=300):
    return _rows(n, seed, lambda k, r: {"set": int(k % 60 == 5), "f": r.randrange(1, 64)})


def servo(seed, n=1800):
    return _rows(n, seed, lambda k, r: dict(set=int(r.random() < 0.02), which=r.randrange(2), to=r.randrange(32)))
