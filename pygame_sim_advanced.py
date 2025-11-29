# pygame_sim_advanced.py
"""
Advanced Pygame simulation (clean, no recording):
- Uses existing TrafficEnvironment and DQNAgent (loads model.pth)
- Smooth car sprites, turning animations along curved roundabout paths
- Multi-lane approach (2 lanes per direction)
- Pedestrian crossings with walking pedestrians
- Speed slider: press 1 (0.5x), 2 (1x), 3 (2x)
- Stop simulation with ESC or window close
"""

import math
import os
import sys
import time
import random
import numpy as np
import pygame            # works with pygame-ce installed as pygame

# =========================
# COLOR DEFINITIONS
# =========================
RED = (255, 0, 0)
YELLOW = (255, 215, 0)
GREEN = (0, 200, 0)

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREY = (120, 120, 120)
DARK_GREY = (60, 60, 60)

ROAD_EDGE = (30, 30, 30)
LANE_COLOR = (170, 170, 170)

SHADOW = (0, 0, 0, 90)
PEDESTRIAN_COLOR = (240, 200, 200)

# ---------------- Settings ----------------
WIDTH, HEIGHT = 900, 700
FPS_BASE = 60                     # base fps
ACTION_INTERVAL_SECONDS = 1.0     # agent acts each 1 simulated second
YELLOW_DURATION_SECONDS = 0.4     # yellow time before switching
ROUNDABOUT_RADIUS = 110
INNER_ROUND_RADIUS = ROUNDABOUT_RADIUS - 30
APPROACH_OUTER = 300
LANE_GAP = 18                     # pixels between parallel lanes
CAR_LENGTH = 28
CAR_WIDTH = 14
PEDESTRIAN_SPEED = 40             # pixels/sec
PEDESTRIAN_SPAWN_INTERVAL = 8.0   # seconds
MAX_MOVING_CARS = 200

BG_COLOR = (100, 100, 110)
ROAD_COLOR = (40, 40, 40)
LANE_MARK_COLOR = (180, 180, 180)
CAR_COLORS = [(60, 160, 220), (220, 120, 60), (80, 200, 120), (200, 80, 200)]

# ---------------- Pygame init ----------------
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Advanced RL Traffic Simulation (No Recording)")
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 20)
bigfont = pygame.font.SysFont(None, 24)

# center
CX, CY = WIDTH // 2, HEIGHT // 2

# ---------------- Environment & Agent ----------------
# import your existing files (must be in same folder)
# traffic_env must expose TrafficEnvironment and env.step returns either (s,r,d,i) or (s,r,d)
from traffic_env import TrafficEnvironment
from dqn_agent import DQNAgent

env = TrafficEnvironment(max_steps=1000)
state = env.reset()
prev_state = state.copy()

agent = DQNAgent(state_dim=4, action_dim=2)
if os.path.exists("model.pth"):
    try:
        agent.load("model.pth")
        agent.epsilon = 0.0
        print("Loaded model.pth — running deterministic agent.")
    except Exception as e:
        print("Failed to load model.pth:", e)
        agent.epsilon = 1.0
else:
    print("No model.pth found — agent will act randomly.")
    agent.epsilon = 1.0

# ---------------- Helpers: geometry ----------------
def deg2rad(a): return math.radians(a)
def polar(cx, cy, r, angle_deg):
    a = deg2rad(angle_deg)
    return cx + r * math.cos(a), cy + r * math.sin(a)

# Approach entry angles for directions: N (top) = -90, E = 0, S = 90, W = 180
ENTRY_ANGLES = [-90, 0, 90, 180]

# lane offsets for two lanes per approach (outer lane and inner lane)
LANE_OFFSETS = [ -LANE_GAP/2, +LANE_GAP/2 ]

# ---------------- Queue spacing helper (NEW) ----------------
def get_queue_offset(i, max_stack_distance=140, base_spacing=22):
    """
    Return the radial spacing offset for queued cars.
    Spacing compresses when queue grows so cars never enter the roundabout.
    - i: index in queue (0 = nearest to roundabout)
    - max_stack_distance: maximum radial distance from approach tip to allow stacks
    - base_spacing: normal spacing between cars
    """
    # How many cars can fit without compression
    if base_spacing <= 0:
        base_spacing = 22
    max_non_compress = max_stack_distance // base_spacing

    if i < max_non_compress:
        return i * base_spacing
    else:
        # compress: fit i+1 cars within max_stack_distance
        # compute spacing that would fit (simple proportional)
        spacing = max_stack_distance / (i + 1)
        return int(round(i * spacing))

# ---------------- Moving vehicle class ----------------
class CarSprite:
    def __init__(self, direction, lane_index=0, color=None, start_t=0.0):
        """
        direction: 0=N,1=E,2=S,3=W (drawing dirs)
        lane_index: 0 outer lane, 1 inner lane
        start_t: progress along full path (0..1)
        """
        self.direction = direction
        self.lane_index = lane_index
        self.t = start_t
        self.color = color or random.choice(CAR_COLORS)
        # base speed factor (progress per second). We'll multiply by speed scale
        self.base_speed = 0.28 + random.random() * 0.18  # progress/sec at 1x
        # physical dims for drawing
        self.length = CAR_LENGTH
        self.width = CAR_WIDTH
        self.finished = False

    def update(self, dt, speed_scale=1.0):
        self.t += self.base_speed * dt * speed_scale
        if self.t >= 1.0:
            self.finished = True

    def get_pos_and_angle(self):
        t = self.t
        entry_angle = ENTRY_ANGLES[self.direction]
        # lane radii
        if self.lane_index == 0:
            approach_r = APPROACH_OUTER
            travel_r = ROUNDABOUT_RADIUS + 18
        else:
            approach_r = APPROACH_OUTER - (LANE_GAP)
            travel_r = INNER_ROUND_RADIUS

        # approach radial
        if t < 0.25:
            frac = t / 0.25
            r = approach_r - (approach_r - (ROUNDABOUT_RADIUS + 30)) * frac
            x, y = polar(CX, CY, r, entry_angle)
            angle = entry_angle + 90
            return (x, y), angle

        # curve into roundabout
        elif t < 0.55:
            frac = (t - 0.25) / 0.30
            r = ROUNDABOUT_RADIUS + 30 - 20 * frac
            angle = entry_angle + 90 - 90 * frac
            x, y = polar(CX, CY, r, entry_angle + 180*frac*0.5)
            return (x, y), angle

        # travel along roundabout arc
        elif t < 0.85:
            frac = (t - 0.55) / 0.30
            start_angle = entry_angle
            sweep = 180
            angle_deg = start_angle + sweep * frac
            x, y = polar(CX, CY, travel_r, angle_deg)
            return (x, y), angle_deg + 90

        # exit radial outward
        else:
            frac = (t - 0.85) / 0.15
            exit_angle = (entry_angle + 180) % 360
            r = (ROUNDABOUT_RADIUS + 30) + (APPROACH_OUTER - (ROUNDABOUT_RADIUS + 30)) * frac
            x, y = polar(CX, CY, r, exit_angle)
            angle = exit_angle + 90
            return (x, y), angle

    def draw(self, surf):
        (x, y), angle = self.get_pos_and_angle()
        # soft shadow
        shadow = pygame.Surface((self.length+6, self.width+6), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow, (0,0,0,80), shadow.get_rect())
        shadow_rot = pygame.transform.rotate(shadow, -angle)
        surf.blit(shadow_rot, shadow_rot.get_rect(center=(x+3, y+3)))
        # car rectangle
        rect_surf = pygame.Surface((self.length, self.width), pygame.SRCALPHA)
        rect_surf.fill(self.color)
        rot = pygame.transform.rotate(rect_surf, -angle)
        r = rot.get_rect(center=(x, y))
        surf.blit(rot, r.topleft)

# ---------------- Pedestrian ----------------
class Pedestrian:
    def __init__(self, start_pos, end_pos, spawn_time):
        self.start = np.array(start_pos, dtype=float)
        self.end = np.array(end_pos, dtype=float)
        self.pos = self.start.copy()
        self.speed = PEDESTRIAN_SPEED
        self.start_time = spawn_time
        self.finished = False

    def update(self, dt, speed_scale=1.0):
        dir_vec = self.end - self.pos
        dist = np.linalg.norm(dir_vec)
        if dist < 2:
            self.finished = True
            return
        move = dir_vec / (dist if dist != 0 else 1) * (self.speed * dt * speed_scale)
        self.pos += move

    def draw(self, surf):
        x, y = int(self.pos[0]), int(self.pos[1])
        # small shadow
        pygame.draw.circle(surf, (0,0,0), (x+2, y+2), 6)
        pygame.draw.circle(surf, PEDESTRIAN_COLOR, (x, y), 6)

# ---------------- Simulation lists ----------------
moving_cars = []
pedestrians = []

# traffic light state machine
current_green_side = 0     # 0 = NS, 1 = EW
phase = "NS_GREEN"
yellow_timer = 0.0

def start_yellow_for_current():
    global phase, yellow_timer
    if phase == "NS_GREEN":
        phase = "NS_YELLOW"
    elif phase == "EW_GREEN":
        phase = "EW_YELLOW"
    yellow_timer = 0.0

def finish_yellow_switch():
    global phase, current_green_side, yellow_timer
    if phase == "NS_YELLOW":
        phase = "EW_GREEN"; current_green_side = 1
    elif phase == "EW_YELLOW":
        phase = "NS_GREEN"; current_green_side = 0
    yellow_timer = 0.0

# timing & speed
sim_time = 0.0
last_env_step_time = 0.0
last_frame_time = time.time()
speed_scale = 1.0

# helper: spawn a moving car for departures
def spawn_departures(prev_state, next_state):
    deps = [max(0, int(prev_state[i] - next_state[i])) for i in range(4)]
    # env order [N,S,E,W] -> sprite mapping [N,E,S,W] as used earlier
    mapping = [0, 2, 1, 3]
    for env_idx, dnum in enumerate(deps):
        for _ in range(dnum):
            sprite_dir = mapping[env_idx]
            lane = 0 if random.random() < 0.6 else 1
            if len(moving_cars) < MAX_MOVING_CARS:
                moving_cars.append(CarSprite(sprite_dir, lane_index=lane))

# ---------------- Draw utilities (roads, lanes, crosswalks) ----------------
def draw_background(surf):
    surf.fill(BG_COLOR)
    # big roads
    pygame.draw.rect(surf, ROAD_COLOR, (CX-80, 0, 160, HEIGHT))
    pygame.draw.rect(surf, ROAD_COLOR, (0, CY-80, WIDTH, 160))
    # road edges
    pygame.draw.rect(surf, ROAD_EDGE, (CX-84, 0, 4, HEIGHT))
    pygame.draw.rect(surf, ROAD_EDGE, (CX+80, 0, 4, HEIGHT))
    pygame.draw.rect(surf, ROAD_EDGE, (0, CY-84, WIDTH, 4))
    pygame.draw.rect(surf, ROAD_EDGE, (0, CY+80, WIDTH, 4))
    # dashed lane markers
    for offset in [-20, 20]:
        for i in range(0, HEIGHT, 30):
            pygame.draw.line(surf, LANE_COLOR, (CX+offset, i), (CX+offset, i+15), 3)
        for i in range(0, WIDTH, 30):
            pygame.draw.line(surf, LANE_COLOR, (i, CY+offset), (i+15, CY+offset), 3)
    # roundabout
    pygame.draw.circle(surf, ROAD_EDGE, (CX, CY), ROUNDABOUT_RADIUS+50)
    pygame.draw.circle(surf, DARK_GREY, (CX, CY), ROUNDABOUT_RADIUS)
    # inner texture
    for r in range(ROUNDABOUT_RADIUS - 40, ROUNDABOUT_RADIUS, 5):
        shade = 30 + (r % 20)
        pygame.draw.circle(surf, (shade, shade, shade), (CX, CY), r)
    # crosswalks
    cw = 60
    for dx, dy in [(0,-1), (0,1), (1,0), (-1,0)]:
        px = CX + dx*(ROUNDABOUT_RADIUS + 20)
        py = CY + dy*(ROUNDABOUT_RADIUS + 20)
        if dx == 0:
            pygame.draw.rect(surf, WHITE, (px-cw//2, py-8, cw, 16))
        else:
            pygame.draw.rect(surf, WHITE, (px-8, py-cw//2, 16, cw))

# draw traffic lights with soft glow
def draw_traffic_lights(surf):
    off = ROUNDABOUT_RADIUS + 65
    ns_color = GREEN if phase == "NS_GREEN" else YELLOW if phase == "NS_YELLOW" else RED
    ew_color = GREEN if phase == "EW_GREEN" else YELLOW if phase == "EW_YELLOW" else RED

    def glow(x, y, color):
        # light glow circles (subtle)
        s = pygame.Surface((120,120), pygame.SRCALPHA)
        for idx, r in enumerate([40, 30, 20]):
            alpha = max(6, 60 - idx*18)
            c = (color[0], color[1], color[2], alpha)
            pygame.draw.circle(s, c, (60,60), r)
        surf.blit(s, (x-60, y-60), special_flags=pygame.BLEND_PREMULTIPLIED)

    lights = [
        (CX, CY-off, ns_color),
        (CX, CY+off, ns_color),
        (CX+off, CY, ew_color),
        (CX-off, CY, ew_color),
    ]
    for (x, y, col) in lights:
        glow(x, y, col)
        pygame.draw.circle(surf, BLACK, (x, y), 14)
        pygame.draw.circle(surf, col, (x, y), 10)

# UI overlay
def draw_ui(surf):
    speed_text = bigfont.render(f"Speed: {speed_scale}x   (Press 1=0.5x 2=1x 3=2x) ", True, WHITE)
    surf.blit(speed_text, (12, HEIGHT-40))
    info = font.render(f"Agent epsilon:{agent.epsilon:.3f}  MovingCars:{len(moving_cars)}  Pedestrians:{len(pedestrians)}", True, WHITE)
    surf.blit(info, (12, HEIGHT-18))

# ---------------- Main loop ----------------
running = True
last_env_step_time = 0.0
sim_time = 0.0
last_frame_time = time.time()

# main loop: simulation
while running:
    # dt based on real time and scaled by speed_scale
    now = time.time()
    dt_real = now - last_frame_time
    last_frame_time = now
    dt = dt_real * speed_scale
    sim_time += dt

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_1:
                speed_scale = 0.5
            elif event.key == pygame.K_2:
                speed_scale = 1.0
            elif event.key == pygame.K_3:
                speed_scale = 2.0

    # agent/environment stepping at discrete simulated intervals
    if sim_time - last_env_step_time >= ACTION_INTERVAL_SECONDS:
        last_env_step_time = sim_time
        desired_side = agent.act(state)  # 0 or 1
        # if desired differs and we are green now => start yellow
        if desired_side != current_green_side and phase in ["NS_GREEN", "EW_GREEN"]:
            start_yellow_for_current()
            env_action = current_green_side
        else:
            env_action = current_green_side

        # step env; support env.step returning 3 or 4 elements
        try:
            tmp = env.step(env_action)
            if isinstance(tmp, tuple) and len(tmp) == 4:
                next_state, reward, done, info = tmp
            else:
                next_state, reward, done = tmp
                info = {}
        except Exception as e:
            # fallback (shouldn't happen)
            print("env.step() error:", e)
            next_state, reward, done, info = state, 0, False, {}

        spawn_departures(prev_state, next_state)
        prev_state = next_state.copy()
        state = next_state.copy()

    # handle yellow phase timing
    if phase in ["NS_YELLOW", "EW_YELLOW"]:
        yellow_timer += dt
        if yellow_timer >= YELLOW_DURATION_SECONDS:
            finish_yellow_switch()
            yellow_timer = 0.0

    # spawn pedestrians occasionally
    if random.random() < (dt / PEDESTRIAN_SPAWN_INTERVAL):
        side = random.choice([0,1,2,3])
        if side == 0:
            start = polar(CX, CY, ROUNDABOUT_RADIUS + 60, -90)
            end = polar(CX, CY, ROUNDABOUT_RADIUS + 60, 90)
        elif side == 2:
            start = polar(CX, CY, ROUNDABOUT_RADIUS + 60, 90)
            end = polar(CX, CY, ROUNDABOUT_RADIUS + 60, -90)
        elif side == 1:
            start = polar(CX, CY, ROUNDABOUT_RADIUS + 60, 0)
            end = polar(CX, CY, ROUNDABOUT_RADIUS + 60, 180)
        else:
            start = polar(CX, CY, ROUNDABOUT_RADIUS + 60, 180)
            end = polar(CX, CY, ROUNDABOUT_RADIUS + 60, 0)
        pedestrians.append(Pedestrian(start, end, sim_time))

    # update moving cars
    for car in moving_cars:
        car.update(dt, speed_scale=speed_scale)
    moving_cars[:] = [c for c in moving_cars if not c.finished]

    # update pedestrians
    for ped in pedestrians:
        ped.update(dt, speed_scale=speed_scale)
    pedestrians[:] = [p for p in pedestrians if not p.finished]

    # draw everything
    draw_background(screen)
    draw_traffic_lights(screen)

    # draw queued vehicles as stacks (env order: [N,S,E,W])
    N, S, E, W = map(int, state)

    def draw_stack_for(dir_idx, count):
        angle = ENTRY_ANGLES[dir_idx]
        for i in range(count):
            lane_idx = 0 if (i % 2 == 0) else 1
            lane_offset = LANE_OFFSETS[lane_idx]
            # use compressed offset so stacks never enter roundabout
            offset = get_queue_offset(i, max_stack_distance=APPROACH_OUTER - (ROUNDABOUT_RADIUS + 60), base_spacing=22)
            r = APPROACH_OUTER - offset
            x, y = polar(CX, CY, r, angle)
            if dir_idx in [0,2]:
                pygame.draw.rect(screen, (120,200,255), (x-12 + lane_offset, y-6, 24, 12))
            else:
                pygame.draw.rect(screen, (120,200,255), (x-6, y-12 + lane_offset, 12, 24))

    draw_stack_for(0, N)
    draw_stack_for(2, E)
    draw_stack_for(1, S)
    draw_stack_for(3, W)

    # draw moving cars and pedestrians above
    for car in moving_cars:
        car.draw(screen)
    for p in pedestrians:
        p.draw(screen)

    # UI
    draw_ui(screen)

    pygame.display.flip()
    clock.tick(FPS_BASE)

pygame.quit()
sys.exit()
