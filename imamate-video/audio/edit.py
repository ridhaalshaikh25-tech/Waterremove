# Clean the narration: drop retakes, remove breaths and room noise between phrases,
# tighten pauses, and write the new timeline (scene starts and cue words) for the video.
import json, sys
import numpy as np

SR = 48000
a = np.fromfile('audio/dn.f32', dtype=np.float32)
words = [w for s in json.load(open('audio/words.json')) for w in s['words']]

# retakes to drop (original seconds): the first take of each repeated phrase
CUTS = [
    (61.55, 64.45),    # "سمانة المغربية وقيل" -> keep the second "سمانة المغربية"
    (143.95, 149.85),  # first "ففيه التقى نسل الحسن ونسل الحسين"
    (200.25, 206.80),  # first "الإمام الأول علي بن أبي طالب، أمير المؤمنين"
    (246.75, 249.45),  # "وأصلهما واحد" -> "وأصلها واحد"
]
START = 2.2
# paragraph (scene) starts in the original, by the first word of each
SCENE_AT = [('intro', 2.38), ('mahdi', 20.90), ('askari', 35.42), ('hadi', 48.58), ('jawad', 66.50), ('rida', 81.68),
            ('kazim', 95.20), ('sadiq', 110.38), ('baqir', 128.10), ('sajjad', 155.92), ('husayn', 171.96),
            ('hasan', 187.16), ('ali', 197.70), ('zahra', 217.94), ('outro', 233.76)]

hop = int(.01 * SR); win = int(.03 * SR)
nfr = (len(a) - win) // hop
fr = np.lib.stride_tricks.sliding_window_view(a, win)[::hop][:nfr]
db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)

def voicing(x):  # normalised autocorrelation peak in the 75-400 Hz pitch range
    x = x - x.mean(); e = (x * x).sum()
    if e < 1e-7: return 0.
    c = np.correlate(x, x, 'full')[len(x) - 1:]
    lo, hi = SR // 400, SR // 75
    return float(c[lo:hi].max() / e)
voiced = np.array([voicing(fr[i]) if db[i] > -40 else 0. for i in range(nfr)])

active = db > -42
# fill short holes (stops, short gaps inside a word)
def runs(mask):
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]: j += 1
            out.append([i, j]); i = j
        else: i += 1
    return out
isl = runs(active)
merged = []
for s, e in isl:
    if merged and s - merged[-1][1] <= 12: merged[-1][1] = e   # gaps under 120 ms belong to the word
    else: merged.append([s, e])
# keep islands that contain voiced speech; breaths and clicks are unvoiced and quiet
keep_isl, dropped = [], []
for s, e in merged:
    v = (voiced[s:e] > .45).sum(); peak = db[s:e].max()
    if v >= 4 and peak > -30: keep_isl.append([s / 100, e / 100])
    else: dropped.append((round(s / 100, 2), round(e / 100, 2), round(float(peak), 1), int(v)))
print('dropped as breath/noise:', len(dropped)); [print('  ', d) for d in dropped[:60]]

def in_cut(t0, t1): return any(t0 < c1 and t1 > c0 for c0, c1 in CUTS)
# split islands across cut edges, remove cut parts
segs = []
for s, e in keep_isl:
    if e <= START: continue
    parts = [[max(s, START), e]]
    for c0, c1 in CUTS:
        nxt = []
        for p0, p1 in parts:
            if p1 <= c0 or p0 >= c1: nxt.append([p0, p1])
            else:
                if p0 < c0: nxt.append([p0, c0])
                if p1 > c1: nxt.append([c1, p1])
        parts = nxt
    segs += [p for p in parts if p[1] - p[0] > .06]

scene_starts = [t for _, t in SCENE_AT[1:]]
PAD = .06                          # keep a little air around each phrase
GAP_IN, GAP_SCENE, GAP_SENT = .32, 1.0, .55
out, mapping, cur = [], [], .5     # 0.5 s of silence at the head
fade = int(.012 * SR)
for i, (s, e) in enumerate(segs):
    s0, e0 = max(0, s - PAD), e + PAD
    if i:
        ps = segs[i - 1][1]; raw = s - ps
        boundary = any(ps <= st + .05 and s >= st - .4 for st in scene_starts) or any(ps <= st + .3 and st <= s + .1 for st in scene_starts)
        gap = GAP_SCENE if boundary else (min(raw, GAP_SENT) if raw > .6 else min(raw, GAP_IN))
        cur += max(gap - 2 * PAD, .05)
    chunk = a[int(s0 * SR):int(e0 * SR)].copy()
    ramp = np.linspace(0, 1, fade); chunk[:fade] *= ramp; chunk[-fade:] *= ramp[::-1]
    out.append((int(cur * SR), chunk)); mapping.append((s0, e0, cur))
    cur += e0 - s0
total = cur + 1.0
y = np.zeros(int(total * SR), dtype=np.float32)
for o, c in out: y[o:o + len(c)] += c
y.astype(np.float32).tofile('audio/edited.f32')

def remap(t):  # original time -> new time (the start of the next kept segment if t falls in a gap)
    for s0, e0, c in mapping:
        if t < s0: return c
        if t <= e0: return c + (t - s0)
    return total
new_scene = {name: round(remap(t) - (.25 if name != 'intro' else 0), 2) for name, t in SCENE_AT}
new_scene['intro'] = 0
cues = {}
def cue(name, word, after, before=1e9):
    w = next(w for w in words if w['s'] >= after - .05 and w['s'] < before and word in w['w'] and not in_cut(w['e'] - .05, w['e']))
    cues[name] = round(remap(max(w['s'], next((c1 for c0, c1 in CUTS if c0 <= w['s'] < c1), w['s'])) + .05), 2)
cue('verse', 'ذرية', 4); cue('title', 'هذه', 9)
SC = dict(SCENE_AT)
order = [n for n, _ in SCENE_AT]
for n in order[1:-1]:
    nxt = SC[order[order.index(n) + 1]]
    try: cue(n + ':father', 'أبو', SC[n], nxt)
    except StopIteration: pass
    try: cue(n + ':mother', 'وأمها' if n == 'zahra' else 'وأم', SC[n], nxt)
    except StopIteration: pass
cue('baqir:meet', 'ففيه', 149.8)
cue('hasan:side', 'وإلى', 189)
cue('outro:root', 'وأصلها', 249); cue('outro:verse', 'ذرية', 253.5)
json.dump({'scenes': new_scene, 'cues': cues, 'total': round(total, 2)}, open('audio/timing.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps({'scenes': new_scene, 'cues': cues, 'total': round(total, 2)}, ensure_ascii=False))
