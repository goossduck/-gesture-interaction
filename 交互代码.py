import cv2
import mediapipe as mp
import pygame as pg
import numpy as np
import math
import random

# --- C: Config ---
W, H = 1000, 700
BG = (5, 5, 10)
FONT_C = (0, 255, 255)
STABLE_FRAMES = 2

pg.init()
pg.mixer.init()
pg.font.init()

font = pg.font.SysFont("Arial", 16, bold=True)

# 【改动1】分离窗口和画板
win = pg.display.set_mode((W, H))  # 真实的窗口
pg.display.set_caption("Hand_Gesture_V5.6_Shake")
scr = pg.Surface((W, H))  # 虚拟画板 (内容画在这里)

clk = pg.time.Clock()

mph = mp.solutions.hands
hds = mph.Hands(max_num_hands=1, min_detection_confidence=0.7)
cap = cv2.VideoCapture(0)

# --- S: Sound ---
sr = 44100
buf = np.random.uniform(-1, 1, int(sr * 0.5)) * np.linspace(1, 0, int(sr * 0.5))
buf = (buf * 32767).astype(np.int16)
snd = pg.sndarray.make_sound(np.column_stack((buf, buf)))
snd.set_volume(0.4)


# --- Logic: Math Helper ---
def dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def get_finger_state(pts):
    s = [0, 0, 0, 0, 0]
    if dist(pts[4], pts[17]) > dist(pts[3], pts[17]): s[0] = 1
    if dist(pts[8], pts[0]) > dist(pts[6], pts[0]): s[1] = 1
    if dist(pts[12], pts[0]) > dist(pts[10], pts[0]): s[2] = 1
    if dist(pts[16], pts[0]) > dist(pts[14], pts[0]): s[3] = 1
    if dist(pts[20], pts[0]) > dist(pts[18], pts[0]): s[4] = 1
    return s


# --- P: Particle Class (保持 V5.6 原样) ---
class P:
    def __init__(self, sx, sy):
        self.x, self.y = sx, sy
        self.boom = False
        self.c = [0, 255, 255]
        self.s = random.randint(1, 3)
        self.sp = random.uniform(10, 18)
        self.vx, self.vy = 0, 0
        self.life = 255

    def to_heart(self):
        self.boom = True
        self.c = [255, 20, 147]
        self.life = 255
        t = random.uniform(0, 2 * math.pi)
        hx = 16 * math.sin(t) ** 3
        hy = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
        m = random.uniform(3.0, 4.0) if random.random() < 0.8 else random.uniform(1.0, 3.0)
        self.vx = hx * 0.18 * m
        self.vy = hy * 0.18 * m

    def to_ring(self):
        self.boom = True
        self.c = [100, 255, 255]
        self.life = 255
        t = random.uniform(0, 2 * math.pi)
        sp = random.uniform(12, 14) if random.random() < 0.9 else random.uniform(8, 11)
        self.vx = math.cos(t) * sp
        self.vy = math.sin(t) * sp

    def to_spiral(self):
        self.boom = True
        self.c = [138, 43, 226]
        self.life = 255
        arm = random.choice([0, 2.09, 4.18])
        t = random.uniform(0, 4 * math.pi)
        angle = t + arm
        sp = (5 + (t / 10) * 15) * random.uniform(0.9, 1.1)
        self.vx = math.cos(angle) * sp
        self.vy = math.sin(angle) * sp

    def to_star(self):
        self.boom = True
        self.c = [255, 215, 0]
        self.life = 255
        t = random.uniform(0, 2 * math.pi)
        r = 1 + 0.4 * math.cos(5 * t)
        sp = random.uniform(12, 15) if random.random() < 0.7 else random.uniform(5, 10)
        self.vx = math.cos(t) * sp * r
        self.vy = math.sin(t) * sp * r

    def upd(self, tx, ty):
        if not self.boom:
            dx, dy = tx - self.x, ty - self.y
            d = math.sqrt(dx ** 2 + dy ** 2)
            if d > 20:
                self.x += (dx / d) * self.sp
                self.y += (dy / d) * self.sp
            else:
                self.x += random.uniform(-8, 8)
                self.y += random.uniform(-8, 8)
                self.c[0] = min(255, self.c[0] + 15)
        else:
            self.x += self.vx
            self.y += self.vy
            self.life -= 2.5

    def drw(self, surf):
        if self.life > 0:
            s = pg.Surface((self.s * 2, self.s * 2))
            s.set_alpha(self.life)
            s.fill(self.c)
            surf.blit(s, (int(self.x), int(self.y)))


parts = []
hx, hy = W // 2, H // 2
run = True

last_state = [0, 0, 0, 0, 0]
stable_cnt = 0

# 【改动2】震动变量
shake_val = 0

while run:
    for e in pg.event.get():
        if e.type == pg.QUIT: run = False

    ret, fr = cap.read()
    if not ret: break
    fr = cv2.flip(fr, 1)
    rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    res = hds.process(rgb)

    # 所有的绘制都针对 scr (虚拟画板)
    scr.fill(BG)

    raw_state = [0, 0, 0, 0, 0]
    hand_found = False

    if res.multi_hand_landmarks:
        hand_found = True
        for lm in res.multi_hand_landmarks:
            pts = {}
            for i, pt in enumerate(lm.landmark):
                cx, cy = int(pt.x * W), int(pt.y * H)
                pts[i] = (cx, cy)

            hx, hy = pts[9]
            raw_state = get_finger_state(pts)

    if hand_found:
        if raw_state == last_state:
            stable_cnt += 1
        else:
            stable_cnt = 0
            last_state = raw_state

        act_display = "..."
        if stable_cnt >= STABLE_FRAMES:
            confirmed_state = last_state
            boom_type = None

            if confirmed_state == [0, 0, 0, 0, 0]:
                act_display = "CHARGING"
                for _ in range(60):
                    px = random.choice([0, W]) if random.random() > 0.5 else random.randint(0, W)
                    py = random.randint(0, H) if px in [0, W] else random.choice([0, H])
                    parts.append(P(px, py))

            elif confirmed_state == [1, 1, 1, 1, 1]:
                act_display = "HEART"
                boom_type = "heart"

            elif confirmed_state == [0, 1, 1, 0, 0]:
                act_display = "RING"
                boom_type = "ring"

            elif confirmed_state[1] == 1 and confirmed_state[2] == 0 and confirmed_state[3] == 0 and confirmed_state[
                4] == 1:
                act_display = "SPIRAL"
                boom_type = "spiral"

            elif confirmed_state == [0, 1, 0, 0, 0]:
                act_display = "STAR"
                boom_type = "star"

            if boom_type:
                boom_count = 0
                for p in parts:
                    if not p.boom:
                        if boom_type == "heart":
                            p.to_heart()
                        elif boom_type == "ring":
                            p.to_ring()
                        elif boom_type == "spiral":
                            p.to_spiral()
                        elif boom_type == "star":
                            p.to_star()
                        boom_count += 1

                # 【改动3】触发震动 (幅度设为 8，比较轻微)
                if boom_count > 0:
                    snd.play()
                    shake_val = 8

        txt = font.render(f"Matrix: {last_state} | Effect: {act_display}", True, FONT_C)
        scr.blit(txt, (20, 20))
    else:
        stable_cnt = 0

    for p in parts[:]:
        p.upd(hx, hy)
        p.drw(scr)
        if p.boom and p.life <= 0: parts.remove(p)
    if len(parts) > 4000: parts.pop(0)

    # 【改动4】震动渲染逻辑
    offset_x, offset_y = 0, 0
    if shake_val > 0:
        offset_x = random.randint(-shake_val, shake_val)
        offset_y = random.randint(-shake_val, shake_val)
        shake_val -= 1  # 震动衰减

    # 将虚拟画板贴到窗口上，带上偏移量
    win.blit(scr, (offset_x, offset_y))

    pg.display.flip()
    clk.tick(60)

cap.release()
pg.quit()