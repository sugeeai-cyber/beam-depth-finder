#!/usr/bin/env python3
"""Render a night-highway promo video from a single car photo.

Usage: python3 render_night_drive.py <car_cutout_rgba.png> <out.mp4|png> [--vertical] [--still N]

The car cutout must be the original photo with its background removed
(same pixel size as the source photo). The script reconstructs the photo's
camera from the wheel contact points, builds a 3D-projected highway around
the car and animates it as if a tracking camera were driving with the car.
"""
import sys, math, subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ARGS = sys.argv[1:]
VERTICAL = "--vertical" in ARGS
STILL = int(ARGS[ARGS.index("--still") + 1]) if "--still" in ARGS else None
POS = [a for i, a in enumerate(ARGS) if not a.startswith("--") and (i == 0 or ARGS[i - 1] != "--still")]
SRC, OUT = POS[0], POS[1]

if VERTICAL:   # 9:16 for Reels / Shorts
    W, H = 1080, 1920
    K, OX, OY = 0.62, 22, 770
else:          # 16:9
    W, H = 1920, 1080
    K, OX, OY = 0.72, 360, 262
FPS, DUR = 30, 12.0
KS = K / 0.72          # pixel scale relative to the 16:9 layout
NF = int(FPS * DUR)
SPEED = 30.0           # m/s (~108 km/h)
rng = np.random.default_rng(7)

# ----------------------------------------------------------------- car layer
# measured in the source photo (pixels)
FRONT_CONTACT = (750, 935)
REAR_CONTACT = (1500, 712)
WHEELS = [  # centre, radii of the rim ellipse (source px)
    dict(c=(755, 755), r=(122, 128)),
    dict(c=(1507, 597), r=(70, 86)),
]
LIGHT_BOXES = [  # (x0,y0,x1,y1, kind) source px
    (60, 410, 140, 475, "blue"),
    (170, 460, 305, 540, "red"),
    (295, 445, 435, 555, "head"),
    (410, 385, 650, 645, "drl"),
    (265, 700, 330, 770, "fog"),
    (325, 750, 410, 790, "fog"),
    (1585, 280, 1640, 360, "tail"),
]


def tf(p):
    return (OX + K * p[0], OY + K * p[1])


def prep_car():
    rgba = np.array(Image.open(SRC).convert("RGBA")).astype(np.float32) / 255.0
    src_rgb, a = rgba[..., :3], rgba[..., 3]
    # --- clean alpha: largest component, holes filled (glass/reflections)
    m = (a > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    m = (lab == big).astype(np.uint8)
    ff = m.copy()
    mask = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 1)
    holes = (ff == 0).astype(np.uint8)
    filled = np.clip(m + holes, 0, 1)
    filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    inner = cv2.erode(filled, np.ones((5, 5), np.uint8)).astype(np.float32)
    a = np.where(lab == big, a, 0) * filled
    a[:57, 1132:1172] = 0          # showroom decoration touching the roof
    inner[:57, 1132:1172] = 0
    a = np.maximum(a, inner)
    # pull edge fringe (bright showroom) towards dark
    edge = (a < 0.98)[..., None]
    rgb = np.where(edge, src_rgb * (0.35 + 0.65 * a[..., None] ** 2), src_rgb)

    # --- emissive mask
    hsv = cv2.cvtColor((src_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    val, sat = hsv[..., 2] / 255, hsv[..., 1] / 255
    emis = np.zeros(a.shape, np.float32)
    strobe = {"red": np.zeros_like(emis), "blue": np.zeros_like(emis)}
    tint = {"red": np.zeros_like(emis), "blue": np.zeros_like(emis)}
    hue = hsv[..., 0]
    for x0, y0, x1, y1, kind in LIGHT_BOXES:
        sub = np.zeros_like(emis)
        if kind in ("red", "blue"):
            s = np.clip((val - 0.45) / 0.4, 0, 1) * np.clip((sat - 0.25) / 0.4, 0, 1)
            s = np.maximum(s, np.clip((val - 0.85) / 0.15, 0, 1))
        elif kind == "tail":
            s = np.clip((val - 0.35) / 0.4, 0, 1) * np.clip((sat - 0.4) / 0.4, 0, 1)
        else:
            s = np.clip((val - 0.72) / 0.25, 0, 1) * np.clip((0.55 - sat) / 0.3, 0, 1)
        sub[y0:y1, x0:x1] = s[y0:y1, x0:x1]
        if kind in strobe:
            strobe[kind] = np.maximum(strobe[kind], sub)
            # coloured glow on grille slats etc. that must go dark when the LED is off
            hm = ((hue < 12) | (hue > 160)) if kind == "red" else ((hue > 95) & (hue < 140))
            tm = hm * np.clip((sat - 0.25) / 0.3, 0, 1) * np.clip((val - 0.10) / 0.25, 0, 1)
            box = np.zeros_like(emis)
            box[y0 - 20:y1 + 45, x0 - 20:x1 + 20] = 1
            tint[kind] = np.maximum(np.maximum(tint[kind], tm * box), sub)
        else:
            emis = np.maximum(emis, sub)
    emis *= a
    for k_ in strobe:
        strobe[k_] *= a
        tint[k_] = cv2.GaussianBlur(tint[k_], (0, 0), 1.2) * a

    # --- wheel data (source px) for rotational blur
    green = ((hsv[..., 0] > 25) & (hsv[..., 0] < 50) & (sat > 0.45) & (val > 0.35)).astype(np.uint8)
    green = cv2.dilate(green, np.ones((5, 5), np.uint8))
    return rgb, a, emis, green, strobe, tint


def night_grade(rgb):
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    g = rgb ** 1.55                       # crush mids, keep highlights
    g = g * np.array([0.86, 0.91, 1.0], np.float32)  # moonlit cool
    g = 0.82 * g + 0.18 * (lum ** 1.55)[..., None] * np.array([0.8, 0.9, 1.1], np.float32)
    return g


def rot_blur_wheel(img, green, c, r, angle0, spread, n=24):
    """Rotational motion blur of an elliptical rim region. Returns (patch, mask, box)."""
    cx, cy = c
    rx, ry = r
    R = max(rx, ry)
    x0, y0 = int(cx - rx - 4), int(cy - ry - 4)
    x1, y1 = int(cx + rx + 4), int(cy + ry + 4)
    crop = img[y0:y1, x0:x1].copy()
    gm = green[y0:y1, x0:x1]
    crop8 = (np.clip(crop, 0, 1) * 255).astype(np.uint8)
    inp = cv2.inpaint(crop8, gm, 7, cv2.INPAINT_TELEA).astype(np.float32) / 255
    h, w = crop.shape[:2]
    S = 2 * R + 8
    # ellipse -> circle
    A = np.array([[R / rx, 0, S / 2 - (cx - x0) * R / rx], [0, R / ry, S / 2 - (cy - y0) * R / ry]], np.float32)
    circ = cv2.warpAffine(inp, A, (int(S), int(S)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    acc = np.zeros_like(circ)
    for i in range(n):
        ang = angle0 + spread * (i / (n - 1) - 0.5)
        M = cv2.getRotationMatrix2D((S / 2, S / 2), ang, 1.0)
        acc += cv2.warpAffine(circ, M, (int(S), int(S)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    acc /= n
    Ai = cv2.invertAffineTransform(A)
    back = cv2.warpAffine(acc, Ai, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    m = np.clip((0.97 - d) / 0.06, 0, 1)
    # keep caliper (fixed, does not rotate)
    gsoft = cv2.GaussianBlur(gm.astype(np.float32), (0, 0), 1.5)
    out = back * (1 - gsoft[..., None]) + crop * gsoft[..., None]
    return out, m, (x0, y0, x1, y1)


SRC_RGB, SRC_A, SRC_E, SRC_GREEN, SRC_STROBE, SRC_TINT = prep_car()


def place(src, interp=cv2.INTER_AREA):
    M = np.array([[K, 0, OX], [0, K, OY]], np.float32)
    return cv2.warpAffine(src, M, (W, H), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


CAR_A = place(SRC_A)
CAR_E = place(SRC_E)

# ------------------------------------------------- camera reconstruction
CX = W / 2
CY = OY + K * 286.0  # horizon line (eye level of the photo)
WB = 2.61             # wheelbase (m)
fx_, fy_ = tf(FRONT_CONTACT)
rx_, ry_ = tf(REAR_CONTACT)
slope = (ry_ - fy_) / (rx_ - fx_)
VPX = fx_ + (CY - fy_) / slope


# The wheel-contact line fixes the vanishing point but not the focal length;
# 793 px (16:9 layout) matches the photo's wide-angle look.
F = 793.0 * KS
TH = math.atan((VPX - CX) / F)
CAMH = WB * math.cos(TH) / (F * (1 / (ry_ - CY) - 1 / (fy_ - CY)))
D = np.array([math.sin(TH), 0, math.cos(TH)], np.float32)   # car axis (front->rear)
L = np.array([math.cos(TH), 0, -math.sin(TH)], np.float32)  # lateral, towards camera side
Zf = F * CAMH / (fy_ - CY)
P0 = np.array([(fx_ - CX) * Zf / F, -CAMH, Zf], np.float32)  # near front wheel contact
print(f"f={F:.0f}px  theta={math.degrees(TH):.1f}deg  camera height={CAMH:.2f}m", file=sys.stderr)


def project(u, v, z):
    """ground-frame (u along car axis, v lateral, z up) -> image (x, y, Z)."""
    u, v, z = np.asarray(u, np.float32), np.asarray(v, np.float32), np.asarray(z, np.float32)
    X = P0[0] + u * D[0] + v * L[0]
    Y = P0[1] + z
    Z = P0[2] + u * D[2] + v * L[2]
    Zs = np.maximum(Z, 1e-3)
    return CX + F * X / Zs, CY - F * Y / Zs, Z


# per-pixel rays
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
RX, RY = (xx + 0.5 - CX) / F, -(yy + 0.5 - CY) / F
below = RY < -1e-4
T_G = np.where(below, CAMH / np.maximum(-RY, 1e-4), 1e6).astype(np.float32)
GX, GZ = T_G * RX, T_G
GU = ((GX - P0[0]) * D[0] + (GZ - P0[2]) * D[2]).astype(np.float32)
GV = ((GX - P0[0]) * L[0] + (GZ - P0[2]) * L[2]).astype(np.float32)
DIST = T_G
fu = np.maximum(np.abs(np.gradient(GU, axis=1)), np.abs(np.gradient(GU, axis=0))) + 1e-4
fv = np.maximum(np.abs(np.gradient(GV, axis=1)), np.abs(np.gradient(GV, axis=0))) + 1e-4
fu = np.minimum(fu, 50); fv = np.minimum(fv, 50)

# road layout (v, metres; + is camera side)
V_EDGE_R = 4.65
LANE_DASH = [0.95, -2.75]
V_EDGE_L = -6.45
V_BARRIER = -7.0          # barrier face
BARRIER_H = 0.82
V_MEDIAN_END = -8.2
OPP_DASH = [-12.0]
OPP_EDGE = [-8.7, -15.6]
V_LAMP_POLE = -7.6
LAMP_H = 9.5
LAMP_ARM = 2.0
LAMP_SPACING = 34.0

# barrier ray intersection (plane v = V_BARRIER)
dv_dt = RX * L[0] + 1.0 * L[2]
tb = np.where(np.abs(dv_dt) > 1e-6, (V_BARRIER - (-P0[0] * L[0] - P0[2] * L[2])) / dv_dt, -1)
zb = tb * RY + CAMH
BARRIER = (tb > 0) & (zb >= 0) & (zb <= BARRIER_H) & ((GV < V_BARRIER) | ~below)
BU = ((tb * RX - P0[0]) * D[0] + (tb - P0[2]) * D[2]).astype(np.float32)
BZ = zb.astype(np.float32)

# asphalt texture in (u, v) space, streaked along u (motion)
TEX_DU, TEX_DV, TEX_PU = 0.04, 0.04, 64.0
tex = rng.normal(0, 1, (int(30 / TEX_DV), int(TEX_PU / TEX_DU))).astype(np.float32)
tex = cv2.GaussianBlur(tex, (0, 0), sigmaX=1.0, sigmaY=0.8)
tex_streak = cv2.blur(np.concatenate([tex[:, -40:], tex, tex[:, :40]], 1), (31, 1))[:, 40:-40]
tex_streak = tex_streak / (tex_streak.std() + 1e-6)
TEX_IV = np.clip(((GV + 20) / TEX_DV).astype(np.int32), 0, tex.shape[0] - 1)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def stripe_v(v0, v1):
    lo = np.maximum(GV - fv / 2, v0)
    hi = np.minimum(GV + fv / 2, v1)
    return np.clip((hi - lo) / fv, 0, 1)


def dash_cov(uu, period, length, blur):
    """Box-filtered dash pattern coverage over [uu - w/2, uu + w/2]."""
    w = fu + blur

    def Fi(x):
        return np.floor(x / period) * length + np.minimum(np.mod(x, period), length)

    return (Fi(uu + w / 2) - Fi(uu - w / 2)) / w


# ------------------------------------------------------------ sky (static)
def make_sky():
    sky = np.zeros((H, W, 3), np.float32)
    t = np.clip(yy / CY, 0, 1)[..., None]
    top = np.array([0.004, 0.006, 0.016], np.float32)
    hor = np.array([0.030, 0.038, 0.075], np.float32)
    sky[:] = top + (hor - top) * t ** 2.2
    glow = np.exp(-((CY - yy) / 70.0) ** 2)[..., None] * np.array([0.10, 0.055, 0.03], np.float32)
    sky += glow * (0.6 + 0.4 * np.exp(-((xx - 0.16 * W) / (0.47 * W)) ** 2))[..., None]
    # stars
    n = 700
    sx, sy = rng.uniform(0, W, n), rng.uniform(0, CY - 40, n) ** 1.0
    sb = rng.uniform(0.15, 1.0, n) ** 3 * np.clip((CY - sy) / CY, 0, 1) * 0.9
    star = np.zeros((H, W), np.float32)
    star[sy.astype(int), sx.astype(int)] = sb
    star = cv2.GaussianBlur(star, (0, 0), 0.6) * 2.2
    sky += star[..., None] * np.array([0.85, 0.9, 1.0], np.float32)
    # moon
    mx, my, mr = (0.2 * W, 0.17 * H, 30) if VERTICAL else (260, 140, 26)
    d = np.sqrt((xx - mx) ** 2 + (yy - my) ** 2)
    disc = np.clip(mr + 0.5 - d, 0, 1)
    shade = np.clip(1 - 0.25 * ((xx - mx + 8) ** 2 + (yy - my - 5) ** 2) / mr ** 2, 0.6, 1)
    sky += (disc * shade)[..., None] * np.array([0.95, 0.93, 0.85], np.float32)
    sky += (np.exp(-(d / 70) ** 2) * 0.10 + np.exp(-(d / 260) ** 2) * 0.05)[..., None] * np.array([0.6, 0.7, 0.9], np.float32)
    # distant hills
    xs = np.arange(W)
    hill = CY - (14 + 10 * np.sin(xs / 210 + 1.0) + 7 * np.sin(xs / 77 + 2) + 4 * np.sin(xs / 23))
    hm = (yy >= hill[None, :]) & (yy < CY + 2)
    sky[hm] = sky[hm] * 0.35 + np.array([0.008, 0.010, 0.018], np.float32)
    # city skyline with windows
    layer = np.zeros((H, W, 3), np.float32)
    lmask = np.zeros((H, W), np.float32)
    x = -40
    while x < W + 40:
        bw = int(rng.uniform(14, 46))
        far = np.exp(-((x - 0.23 * W) / (0.36 * W)) ** 2) + 0.35 * np.exp(-((x - 0.89 * W) / (0.16 * W)) ** 2)
        bh = int(rng.uniform(6, 22) + far * rng.uniform(10, 70))
        y0 = int(CY - bh)
        x0, x1 = max(x, 0), min(x + bw, W)
        if x1 > x0:
            lmask[y0:int(CY) + 1, x0:x1] = 1
            for wy in range(y0 + 3, int(CY) - 2, 4):
                for wx in range(x0 + 2, x1 - 2, 4):
                    if rng.random() < 0.18:
                        c = np.array([1.0, 0.75, 0.4]) if rng.random() < 0.8 else np.array([0.7, 0.85, 1.0])
                        layer[wy, wx] = c * rng.uniform(0.25, 0.7)
            if bh > 45 and rng.random() < 0.5:
                layer[y0 - 2, (x0 + x1) // 2] = [1.0, 0.1, 0.05]
        x += bw + int(rng.uniform(0, 6))
    base = np.array([0.006, 0.007, 0.012], np.float32)
    sky = sky * (1 - lmask[..., None]) + base * lmask[..., None] + layer
    sky += cv2.GaussianBlur(layer, (0, 0), 3) * 1.5
    return sky


SKY = make_sky()

# ----------------------------------------------------- glow sprites
def gauss_sprite(sz, sx, sy):
    g = np.mgrid[-sz:sz + 1, -sz:sz + 1].astype(np.float32)
    return np.exp(-(g[1] / sx) ** 2 - (g[0] / sy) ** 2)


def add_glow(img, x, y, color, radius, inten, stretch_y=1.0, stretch_x=1.0):
    r = max(2.0, radius)
    sz = int(min(400, r * 3 * max(stretch_y, stretch_x)))
    x0, y0 = int(x) - sz, int(y) - sz
    x1, y1 = x0 + 2 * sz + 1, y0 + 2 * sz + 1
    if x1 < 0 or y1 < 0 or x0 >= W or y0 >= H:
        return
    g = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = (g[1] - x) / (r * stretch_x), (g[0] - y) / (r * stretch_y)
    d2 = dx * dx + dy * dy
    s = np.exp(-d2 * 4) + 0.25 * np.exp(-d2 * 0.6) + 0.06 / (1 + d2 * 2)
    cx0, cy0 = max(x0, 0), max(y0, 0)
    cx1, cy1 = min(x1, W), min(y1, H)
    s = s[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    img[cy0:cy1, cx0:cx1] += s[..., None] * (np.asarray(color, np.float32) * inten)


# oncoming traffic schedule
ONCOMING = []
t0 = -1.0
while t0 < DUR + 2:
    ONCOMING.append(dict(t=t0, v=float(rng.choice([-10.5, -13.9])), u0=float(rng.uniform(260, 360))))
    t0 += float(rng.uniform(1.2, 2.6))
# same-direction car far ahead in the left lane (we slowly gain on it)
LAMP_COL = np.array([1.0, 0.82, 0.58], np.float32)

CAR_BOTTOM = None


def car_bottom_line():
    a = CAR_A > 0.5
    ys = np.where(a.any(0), H - 1 - np.argmax(a[::-1], axis=0), -1).astype(np.float32)
    xs = np.arange(W)
    ok = ys >= 0
    ys = np.interp(xs, xs[ok], ys[ok])
    return cv2.GaussianBlur(ys[None, :].astype(np.float32), (0, 0), 6)[0], ok


CAR_BOTTOM, CAR_COLS = car_bottom_line()

try:
    FONT_B = "/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf"
    FONT_L = "/usr/share/fonts/opentype/inter/Inter-ExtraLight.otf"
    ImageFont.truetype(FONT_B, 10)
except Exception:
    FONT_B = FONT_L = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def text_layer(lines, alpha):
    """lines: list of (text, font, size, (x,y), tracking, colour)."""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for txt, font, size, (x, y), track, col in lines:
        f = ImageFont.truetype(font, size)
        widths = [d.textlength(ch, font=f) for ch in txt]
        total = sum(widths) + track * (len(txt) - 1)
        cx = x - total / 2 if x is not None else 0
        for ch, w_ in zip(txt, widths):
            d.text((cx, y), ch, font=f, fill=col)
            cx += w_ + track
    arr = np.array(im).astype(np.float32) / 255
    glow = np.array(im.filter(ImageFilter.GaussianBlur(14))).astype(np.float32) / 255
    return arr, glow, alpha


# --------------------------------------------------------------- frame
def render(fi):
    t = fi / FPS
    travel = SPEED * t
    img = SKY.copy()

    # ---- lamps (world u at time t)
    n0 = math.floor((-60 - travel) / LAMP_SPACING)
    lamps = []
    for n in range(n0, n0 + 12):
        u = n * LAMP_SPACING + 7.0 + travel
        if -60 < u < 420:
            lamps.append(u)
    v_head = V_LAMP_POLE + LAMP_ARM

    # ---- road surface
    g = below
    light = np.full((H, W), 0.13, np.float32)
    for u in lamps:
        d2 = (GU - u) ** 2 + (GV - v_head) ** 2
        light += 4.5 * (LAMP_H ** 3) / (d2 + LAMP_H ** 2) ** 1.5
    # car headlight spill ahead of car + red/blue spill
    ahead = np.clip(-(GU + 0.8), 0, None)
    beam = np.exp(-((GV + 0.9) / (1.0 + 0.30 * ahead)) ** 2) * smoothstep(0, 1.5, ahead) * np.exp(-ahead / 30) * 3.0
    light_col = light[..., None] * LAMP_COL + beam[..., None] * np.array([0.85, 0.92, 1.0], np.float32)

    iu = (np.mod(GU - travel, TEX_PU) / TEX_DU).astype(np.int32) % tex.shape[1]
    tx = tex_streak[TEX_IV, iu]
    fade = np.exp(-DIST / 18.0)
    on_road = (GV < V_EDGE_R + 1.2) & (GV > V_MEDIAN_END - 0.0) | ((GV < OPP_EDGE[0] + 0.3) & (GV > OPP_EDGE[1] - 1.0))
    asph = 0.055 * (1 + 0.28 * tx * fade)
    median = (GV <= V_BARRIER) & (GV > V_MEDIAN_END)
    alb = np.where(on_road, asph, 0.025 * (1 + 0.4 * tx * fade))
    alb = np.where(median, 0.07, alb)

    paint = np.zeros((H, W), np.float32)
    mb = SPEED / FPS * 0.5
    for vd in LANE_DASH + OPP_DASH:
        paint = np.maximum(paint, stripe_v(vd - 0.075, vd + 0.075) * dash_cov(GU - travel, 12.0, 3.0, mb))
    for ve in [V_EDGE_R, V_EDGE_L] + OPP_EDGE:
        paint = np.maximum(paint, stripe_v(ve - 0.08, ve + 0.08))
    alb = alb * (1 - paint) + 0.55 * paint

    ground = alb[..., None] * light_col
    # wet sheen: broad soft reflection of the sky glow near horizon
    ground += (np.exp(-DIST / 60) * 0.0 + np.clip(1 - DIST / 400, 0, 1) * 0.004)[..., None]
    # car contact shadow / AO
    ao_u = smoothstep(-1.6, -0.6, GU) * (1 - smoothstep(3.0, 4.2, GU))
    ao_v = smoothstep(-2.6, -1.6, GV) * (1 - smoothstep(-0.2, 0.7, GV))
    ground *= (1 - 0.85 * ao_u * ao_v)[..., None]

    img = np.where(g[..., None], ground, img)

    # ---- median barrier face
    blight = np.full((H, W), 0.08, np.float32)
    for u in lamps:
        d2 = (BU - u) ** 2 + (V_BARRIER - v_head) ** 2 + (LAMP_H - BZ) ** 2
        blight += 2.0 * (LAMP_H ** 3) / (d2 + 1.0) ** 1.5
    bcol = 0.16 * blight[..., None] * LAMP_COL * (0.75 + 0.25 * (BZ / BARRIER_H))[..., None]
    stripe = np.exp(-((BZ - 0.62) / 0.05) ** 2)[..., None] * 0.3 * LAMP_COL * blight[..., None]
    img = np.where(BARRIER[..., None], bcol + stripe * 0.4, img)

    # ---- oncoming headlights (+ wet reflections)
    add = np.zeros((H, W, 3), np.float32)
    for oc in ONCOMING:
        u = oc["u0"] - 2 * SPEED * (t - oc["t"])
        if u < -40 or u > 420 or t < oc["t"]:
            continue
        for dv in (-0.75, 0.75):
            x, y, Z = project(u, oc["v"] + dv, 0.7)
            if Z < 1:
                continue
            r = 0.22 * F / Z
            k = min(1.0, 30 / Z) ** 0.5
            add_glow(add, x, y, (0.9, 0.95, 1.0), max(r, 1.5), 0.9 * k + 0.25)
            xr, yr, _ = project(u, oc["v"] + dv, -0.7)
            add_glow(add, xr, yr, (0.9, 0.95, 1.0), max(r, 1.5), 0.18 * k + 0.05, stretch_y=4.0)

    # ---- streetlight poles (AA mask) + lamp heads
    pole_acc = np.zeros((H, W), np.float32)
    for sub_i in range(3):
      pole_mask = np.zeros((H, W), np.uint8)
      for u0 in sorted(lamps, reverse=True):
        u = u0 - SPEED / FPS * 0.5 * sub_i / 2
        xb, yb, Zb = project(u, V_LAMP_POLE, 0)
        xt, yt, Zt = project(u, V_LAMP_POLE, LAMP_H)
        xa, ya, Za = project(u, v_head, LAMP_H + 0.1)
        if min(Zb, Zt, Za) < 0.8:
            continue
        wpx = max(1, int(round(0.16 * F / Zb)))
        cv2.line(pole_mask, (int(xb * 4), int(yb * 4)), (int(xt * 4), int(yt * 4)), 255, wpx, cv2.LINE_AA, 2)
        cv2.line(pole_mask, (int(xt * 4), int(yt * 4)), (int(xa * 4), int(ya * 4)), 255, max(1, wpx // 2 + 1), cv2.LINE_AA, 2)
        if sub_i == 1:
            r = 0.55 * F / Za
            add_glow(add, xa, ya + 0.6 * r, LAMP_COL, max(r, 2.0), 1.1)
            xr, yr, _ = project(u, v_head, -LAMP_H)
            add_glow(add, xr, min(yr, H + 50), LAMP_COL, max(r * 1.4, 2.0), 0.08, stretch_y=3.0)
      pole_acc += pole_mask.astype(np.float32) / (3 * 255)
    pm = pole_acc[..., None]
    img = img * (1 - pm) + pm * np.array([0.03, 0.03, 0.035], np.float32)
    img += add

    # ---- car (bob, wheel spin, night grade, light sweep)
    bob = 1.0 * math.sin(2 * math.pi * 1.6 * t) + 0.5 * math.sin(2 * math.pi * 3.7 * t + 1)
    src = SRC_RGB.copy()
    wheel_spin = 29.0 * fi   # deg per frame, reads as forward (ccw) spin of the 5-spoke rim
    for wd in WHEELS:
        patch, m, (x0, y0, x1, y1) = rot_blur_wheel(SRC_RGB, SRC_GREEN, wd["c"], wd["r"],
                                                    wheel_spin % 72, 20.0)
        src[y0:y1, x0:x1] = src[y0:y1, x0:x1] * (1 - m[..., None]) + patch * m[..., None]
    # police-style strobe: blue double flash, then red double flash (0.6 s cycle)
    ph = fi % 18
    sb = 1.0 if ph in (0, 1, 4, 5) else 0.0
    sr = 1.0 if ph in (9, 10, 13, 14) else 0.0
    toff = (SRC_TINT["red"] * (1 - sr) + SRC_TINT["blue"] * (1 - sb))[..., None]
    gray = (src @ np.array([0.3, 0.59, 0.11], np.float32))[..., None]
    src = src * (1 - toff) + gray * 0.25 * toff
    e_now = SRC_E + 1.3 * (SRC_STROBE["red"] * sr + SRC_STROBE["blue"] * sb)
    graded = night_grade(np.clip(src, 0, 1))
    # body motion: suspension pitch/roll and a gentle drift within the lane
    drift = 4.0 * KS * math.sin(2 * math.pi * 0.13 * t + 0.5)
    tilt = 0.12 * math.sin(2 * math.pi * 0.7 * t) + 0.05 * math.sin(2 * math.pi * 2.9 * t + 0.3)
    Mb = np.array([[K, 0, OX + drift], [0, K, OY + bob], [0, 0, 1]], np.float32)
    R = np.vstack([cv2.getRotationMatrix2D(tf((1100, 900)), tilt, 1.0), [0, 0, 1]]).astype(np.float32)
    M = (R @ Mb)[:2]
    car = cv2.warpAffine(graded, M, (W, H), flags=cv2.INTER_AREA)
    ca = cv2.warpAffine(SRC_A, M, (W, H), flags=cv2.INTER_AREA)[..., None]
    ce = cv2.warpAffine(e_now, M, (W, H), flags=cv2.INTER_AREA)[..., None]
    lit = cv2.warpAffine(SRC_RGB, M, (W, H), flags=cv2.INTER_AREA)

    # moving reflection band from passing streetlights (front -> rear)
    clum = (car @ np.array([0.3, 0.59, 0.11], np.float32))[..., None]
    sweep = np.zeros((H, W), np.float32)
    overall = 0.0
    for u in lamps:
        # band position along car follows the lamp
        p = (u + 6.0) / 18.0
        if -0.3 < p < 1.4:
            xc = OX + K * (28 + p * 1736)
            band = np.exp(-(((xx - xc) - 0.35 * (yy - (OY + K * 330))) / (85.0 * KS)) ** 2)
            sweep += band * math.exp(-((p - 0.5) / 0.7) ** 2)
        overall += 0.25 * math.exp(-((u - 4) / 10.0) ** 2)
    upper = np.clip((OY + K * 692 - yy) / (300 * KS), 0.25, 1.0)
    sweep = (sweep * upper)[..., None]
    car = car * (1 + overall) + sweep * (0.05 + 1.6 * clum ** 0.8) * LAMP_COL
    # cool rim light from sky on top edges
    car += 0.02 * np.array([0.5, 0.6, 1.0], np.float32)

    # wet-road reflection of the car (mirrored about its bottom line), lights stronger
    by = CAR_BOTTOM + bob
    map_x = xx
    map_y = (2 * by[None, :] - yy).astype(np.float32)
    refl_src = car * 0.22 + lit * ce * 1.6
    refl = cv2.remap(np.ascontiguousarray(refl_src * ca), map_x, map_y, cv2.INTER_LINEAR, borderValue=0)
    refl = cv2.GaussianBlur(refl, (0, 0), sigmaX=3, sigmaY=10)
    rfade = np.clip(1 - (yy - by[None, :]) / (170 * KS), 0, 1)[..., None] * (yy > by[None, :] - 2)[..., None]
    img += refl * rfade * 0.9

    for on, col, sx_ in ((sb, (0.25, 0.4, 1.0), 100), (sr, (1.0, 0.12, 0.1), 240)):
        if on:
            gx, gy = tf((sx_, 930))
            add_glow(img, gx + drift, gy, col, 300 * KS, 0.22, stretch_x=1.8, stretch_y=0.7)
            gx, gy = tf((sx_ + 60, 1150))
            add_glow(img, gx + drift, gy, col, 160 * KS, 0.18, stretch_y=2.5)
            img += 0.012 * np.array(col, np.float32)
    img = img * (1 - ca) + car * ca
    # emissive lights at full photo brightness + bloom
    emis = lit * ce * 1.25
    img = img * (1 - ce * 0.8) + emis + img * 0  # noqa
    small = cv2.resize(emis, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    bloom = cv2.GaussianBlur(small, (0, 0), 3) * 1.2 + cv2.GaussianBlur(small, (0, 0), 12) * 1.6
    img += cv2.resize(bloom, (W, H), interpolation=cv2.INTER_LINEAR)
    # anamorphic streak on headlights + DRL
    pulse = 0.85 + 0.15 * math.sin(2 * math.pi * 0.5 * t)
    st = cv2.GaussianBlur(small, (0, 0), sigmaX=60, sigmaY=0.8)
    img += cv2.resize(st, (W, H)) * np.array([0.35, 0.6, 1.4], np.float32) * 2.2 * pulse
    for (hx, hy) in [(365, 485), (365, 525)]:
        x, y = tf((hx, hy))
        add2 = np.zeros((H, W, 3), np.float32)
    # headlight lens glow (headlights face the camera)
    for (hx, hy, s) in [(335, 482, 1.0), (395, 485, 0.8), (335, 527, 0.9), (395, 530, 0.7)]:
        x, y = tf((hx, hy))
        add_glow(img, x, y + bob, (0.85, 0.92, 1.0), 26 * s * KS, 0.35)

    # ---- grade, vignette, grain
    vig = 1 - 0.55 * (((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H * 0.52) / (H * 0.75)) ** 2)
    img *= np.clip(vig, 0.3, 1)[..., None]
    img += rng.normal(0, 0.006, (H, W, 1)).astype(np.float32)

    # ---- camera move: slow push-in + micro shake
    z = 1.0 + 0.05 * (t / DUR)
    sx = 1.2 * math.sin(2 * math.pi * 0.9 * t) + 0.6 * math.sin(2 * math.pi * 2.3 * t + 0.4)
    sy = 0.9 * math.sin(2 * math.pi * 1.3 * t + 1.1) + 0.5 * math.sin(2 * math.pi * 3.1 * t)
    Mz = cv2.getRotationMatrix2D((W * 0.5, OY + K * 500), 0.08 * math.sin(2 * math.pi * 0.4 * t), z)
    Mz[0, 2] += sx
    Mz[1, 2] += sy
    img = cv2.warpAffine(img, Mz, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # ---- titles
    def fade(a, b, c, d):
        return float(np.clip((t - a) / (b - a), 0, 1) * np.clip((d - t) / (d - c), 0, 1))

    a1 = fade(1.2, 2.2, 4.6, 5.4)
    if a1 > 0:
        lines = ([("OWN THE NIGHT", FONT_L, 52, (W / 2, 470), 20, (235, 240, 255, 255))] if VERTICAL else
                 [("OWN THE NIGHT", FONT_L, 46, (W / 2, 70), 22, (235, 240, 255, 255))])
        arr, gl, _ = text_layer(lines, a1)
        img = img * (1 - arr[..., 3:] * a1) + arr[..., :3] * arr[..., 3:] * a1 + gl[..., :3] * gl[..., 3:] * 0.4 * a1
    a2 = fade(8.6, 9.6, 11.6, 12.5)
    if a2 > 0:
        img *= 1 - 0.25 * a2
        if VERTICAL:
            lines = [("SELTOS", FONT_B, 170, (W / 2, 330), 30, (255, 255, 255, 255)),
                     ("HTK (O) TURBO", FONT_L, 46, (W / 2, 540), 14, (210, 222, 255, 255)),
                     ("2026 FACELIFT", FONT_L, 46, (W / 2, 605), 14, (210, 222, 255, 255))]
        else:
            lines = [("SELTOS", FONT_B, 150, (W / 2, 40), 34, (255, 255, 255, 255)),
                     ("HTK (O) TURBO  ·  2026 FACELIFT", FONT_L, 38, (W / 2, 215), 10, (210, 222, 255, 255))]
        arr, gl, _ = text_layer(lines, a2)
        img = img * (1 - arr[..., 3:] * a2) + arr[..., :3] * arr[..., 3:] * a2 + gl[..., :3] * gl[..., 3:] * np.array([0.5, 0.7, 1.4]) * a2

    # fade in / out
    img *= min(1.0, t / 0.8) * min(1.0, (DUR - t) / 0.5)

    # ---- tone map (soft shoulder)
    x = np.maximum(img, 0)
    sh = 0.82
    x = np.where(x < sh, x, sh + (1 - sh) * (1 - np.exp(-(x - sh) / (1 - sh))))
    x = x ** (1 / 1.08)
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def worker(i):
    return render(i).tobytes()


if __name__ == "__main__":
    if STILL is not None:
        Image.fromarray(render(STILL)).save(OUT)
        sys.exit(0)
    from multiprocessing import Pool
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
    with Pool(4) as pool:
        for k, buf in enumerate(pool.imap(worker, range(NF), chunksize=2)):
            ff.stdin.write(buf)
            if k % 30 == 0:
                print(f"frame {k}/{NF}", file=sys.stderr, flush=True)
    ff.stdin.close()
    ff.wait()
