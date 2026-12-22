import math
import os
import sys
import urllib.request
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import pygame

# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================
WIDTH, HEIGHT = 1280, 800
FPS = 60
NUM_SWORDS = 260
NUM_STARS = 180

# 3D Camera Parameters
CAM_Z = -640.0
FOV = 620.0

# Gesture / Formation Modes
MODE_LOTUS = 1   # Open Palm (5 fingers) -> Radial Lotus / Sunburst Ring
MODE_DRAGON = 2  # Two Fingers (Index + Middle) -> Flowing Serpentine Dragon
MODE_SPHERE = 3  # Closed Fist -> 3D Swirling Sword Sphere
MODE_ASCEND = 4  # Three Fingers (Thumb + Index + Pinky) -> Ascending Array + Golden Halo

MODE_NAMES = {
    MODE_LOTUS: "1: OPEN PALM (Radial Lotus Ring)",
    MODE_DRAGON: "2: TWO FINGERS (Dragon Stream)",
    MODE_SPHERE: "3: CLOSED FIST (3D Sword Orb)",
    MODE_ASCEND: "4: THUMB+INDEX+PINKY (Wan Jian Gui Zong)",
}


# ==========================================
# HAND GESTURE TRACKER (MediaPipe + Fallback)
# ==========================================
class HandController:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.has_camera = self.cap.isOpened()
        if self.has_camera:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.use_solutions = False
        self.hands = None
        self.landmarker = None
        self.timestamp_ms = 0

        self._init_mediapipe()

        self.target_x = 0.0
        self.target_y = 0.0
        self.detected = False
        self.current_mode = MODE_LOTUS
        self._candidate_mode = MODE_LOTUS
        self._candidate_frames = 0
        self.preview_surface = None

    def _init_mediapipe(self):
        if not self.has_camera:
            return
        try:
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                self.mp_hands = mp.solutions.hands
                self.hands = self.mp_hands.Hands(
                    static_image_mode=False,
                    max_num_hands=1,
                    min_detection_confidence=0.65,
                    min_tracking_confidence=0.6,
                )
                self.use_solutions = True
                return
        except Exception:
            pass

        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
            if not os.path.exists(model_path):
                url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
                urllib.request.urlretrieve(url, model_path)

            base_options = mp_python.BaseOptions(model_asset_path=model_path)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.65,
                min_tracking_confidence=0.6,
            )
            self.landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as e:
            print(f"[Info] MediaPipe init warning: {e}. Keyboard (1-4) & Mouse active.")

    @staticmethod
    def _dist(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)

    def _classify_landmarks(self, lm):
        wrist = lm[0]

        index_ext = self._dist(lm[8], wrist) > self._dist(lm[6], wrist) * 1.15
        middle_ext = self._dist(lm[12], wrist) > self._dist(lm[10], wrist) * 1.15
        ring_ext = self._dist(lm[16], wrist) > self._dist(lm[14], wrist) * 1.15
        pinky_ext = self._dist(lm[20], wrist) > self._dist(lm[18], wrist) * 1.15
        thumb_ext = (
            self._dist(lm[4], lm[5]) > self._dist(lm[3], lm[5]) * 1.12
            and self._dist(lm[4], lm[17]) > self._dist(lm[3], lm[17]) * 1.08
        )

        four_fingers = [index_ext, middle_ext, ring_ext, pinky_ext]
        ext_count = sum(four_fingers) + (1 if thumb_ext else 0)

        if not any(four_fingers) and not thumb_ext:
            mode = MODE_SPHERE
            focus = lm[9]
        elif index_ext and middle_ext and not ring_ext and not pinky_ext:
            mode = MODE_DRAGON
            focus = lm[8]
        elif (thumb_ext and index_ext and pinky_ext and not middle_ext and not ring_ext) or ext_count == 3:
            mode = MODE_ASCEND
            focus = lm[9]
        elif sum(four_fingers) >= 4:
            mode = MODE_LOTUS
            focus = lm[9]
        else:
            mode = self.current_mode
            focus = lm[9]

        return mode, focus

    def update(self):
        if not self.has_camera:
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        landmarks = None

        if self.use_solutions and self.hands is not None:
            res = self.hands.process(rgb)
            if res.multi_hand_landmarks:
                landmarks = res.multi_hand_landmarks[0].landmark
        elif self.landmarker is not None:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            self.timestamp_ms += 16
            res = self.landmarker.detect_for_video(mp_img, self.timestamp_ms)
            if res.hand_landmarks:
                landmarks = res.hand_landmarks[0]

        if landmarks is not None:
            self.detected = True
            mode, focus = self._classify_landmarks(landmarks)

            if mode == self._candidate_mode:
                self._candidate_frames += 1
                if self._candidate_frames >= 4:
                    self.current_mode = mode
            else:
                self._candidate_mode = mode
                self._candidate_frames = 1

            raw_x = (focus.x - 0.5) * 920.0
            raw_y = (focus.y - 0.5) * 580.0
            self.target_x += (raw_x - self.target_x) * 0.25
            self.target_y += (raw_y - self.target_y) * 0.25

            h, w, _ = rgb.shape
            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),
                (0, 5), (5, 6), (6, 7), (7, 8),
                (5, 9), (9, 10), (10, 11), (11, 12),
                (9, 13), (13, 14), (14, 15), (15, 16),
                (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
            ]
            for a, b in connections:
                pa = (int(landmarks[a].x * w), int(landmarks[a].y * h))
                pb = (int(landmarks[b].x * w), int(landmarks[b].y * h))
                cv2.line(rgb, pa, pb, (40, 220, 155), 2)
            for p in landmarks:
                cv2.circle(rgb, (int(p.x * w), int(p.y * h)), 3, (245, 200, 70), -1)
        else:
            self.detected = False

        small = cv2.resize(rgb, (210, 140))
        self.preview_surface = pygame.surfarray.make_surface(np.transpose(small, (1, 0, 2)))

    def close(self):
        if self.has_camera:
            self.cap.release()
        if self.hands is not None:
            self.hands.close()


# ==========================================
# CRISP RGBA SWORD & HALO TEXTURES (NO WHITEOUT)
# ==========================================
def create_sword_sprite(length=86, thickness=30, streak_mode=False, brightness=0.85):
    """Generates a crisp, well-defined jade-cyan & gold sword with controlled alpha glow."""
    y, x = np.mgrid[0:thickness, 0:length].astype(np.float32)
    cy = thickness / 2.0
    dy = np.abs(y - cy)
    u = x / float(length)

    # 1. Crisp Blade Geometry (u = 0.25 to 0.97)
    blade_mask = (u >= 0.25) & (u <= 0.97)
    blade_prog = np.clip((u - 0.25) / 0.72, 0.0, 1.0)
    half_w = (1.0 - blade_prog ** 1.1) * (thickness * (0.085 if streak_mode else 0.11)) + 0.55

    # Sharp inner ridge + solid jade body + very soft tight aura
    ridge = np.exp(-((dy / np.maximum(half_w * 0.35, 0.35)) ** 2)) * blade_mask
    body = np.exp(-((dy / np.maximum(half_w * 0.95, 0.75)) ** 2)) * blade_mask
    aura = np.exp(-((dy / np.maximum(half_w * 2.1, 1.4)) ** 2)) * blade_mask

    # 2. Golden Crossguard (u around 0.26)
    guard_u = np.abs(u - 0.26)
    guard_h = thickness * (0.22 if streak_mode else 0.36)
    guard_solid = np.exp(-((guard_u / 0.020) ** 2)) * np.exp(-((dy / (guard_h * 0.75)) ** 2))
    guard_aura = np.exp(-((guard_u / 0.036) ** 2)) * np.exp(-((dy / guard_h) ** 2))

    # 3. Golden Hilt & Tail (u = 0.03 to 0.25)
    hilt_mask = (u >= 0.03) & (u < 0.25)
    hilt_taper = np.clip((u - 0.03) / 0.22, 0.15, 1.0)
    hilt_body = np.exp(-((dy / (thickness * 0.065)) ** 2)) * hilt_mask * hilt_taper

    # Color composition (Deep Jade-Cyan Blade + Rich Amber-Gold Hilt)
    r = np.zeros((thickness, length), dtype=np.float32)
    g = np.zeros((thickness, length), dtype=np.float32)
    b = np.zeros((thickness, length), dtype=np.float32)
    a = np.zeros((thickness, length), dtype=np.float32)

    # Blade RGB: deep teal/jade base (20, 185, 165) + bright ice-cyan center ridge (180, 250, 240)
    r += body * 22.0 + ridge * 165.0 + aura * 12.0
    g += body * 190.0 + ridge * 65.0 + aura * 120.0
    b += body * 170.0 + ridge * 75.0 + aura * 110.0
    a += body * 215.0 + ridge * 40.0 + aura * 42.0

    # Crossguard & Hilt RGB: rich warm gold (245, 175, 35)
    gold_core = np.clip(guard_solid * 1.15 + hilt_body * 0.95, 0.0, 1.2)
    r += gold_core * 245.0 + guard_aura * 90.0
    g += gold_core * 175.0 + guard_aura * 60.0
    b += gold_core * 35.0 + guard_aura * 15.0
    a += gold_core * 225.0 + guard_aura * 45.0

    # Apply user brightness factor cleanly
    r = np.clip(r * brightness, 0, 255).astype(np.uint8)
    g = np.clip(g * brightness, 0, 255).astype(np.uint8)
    b = np.clip(b * brightness, 0, 255).astype(np.uint8)
    alpha = np.clip(a * (0.75 + 0.25 * brightness), 0, 245).astype(np.uint8)

    rgba = np.stack([r, g, b, alpha], axis=-1)
    surf = pygame.image.frombuffer(rgba.tobytes(), (length, thickness), "RGBA")
    return surf.convert_alpha()


def create_halo_sprite(rx=360, ry=60):
    """Generates a warm, non-blinding golden celestial ring for Mode 4."""
    w, h = rx * 2 + 80, ry * 2 + 80
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2.0, h / 2.0

    nx = (x - cx) / float(rx)
    ny = (y - cy) / float(ry)
    ell_r = np.sqrt(nx * nx + ny * ny)

    ring_dist = np.abs(ell_r - 1.0)
    core = np.exp(-((ring_dist / 0.018) ** 2))
    outer_bloom = np.exp(-((ring_dist / 0.11) ** 2)) * 0.35
    inner_ring = np.exp(-((np.abs(ell_r - 0.87) / 0.012) ** 2)) * 0.45

    intensity = np.clip(core + outer_bloom + inner_ring, 0.0, 1.0)
    r = np.clip(intensity * 235.0, 0, 255).astype(np.uint8)
    g = np.clip(intensity * 170.0, 0, 255).astype(np.uint8)
    b = np.clip(intensity * 45.0, 0, 255).astype(np.uint8)
    alpha = np.clip(intensity * 165.0, 0, 180).astype(np.uint8)

    rgba = np.stack([r, g, b, alpha], axis=-1)
    surf = pygame.image.frombuffer(rgba.tobytes(), (w, h), "RGBA")
    return surf.convert_alpha()


# ==========================================
# SWORD SWARM SIMULATION ENGINE
# ==========================================
class SwordSwarmSimulation:
    def __init__(self):
        rng = np.random.default_rng(42)

        self.pos = rng.uniform(-250, 250, size=(NUM_SWORDS, 3)).astype(np.float32)
        self.vel = np.zeros((NUM_SWORDS, 3), dtype=np.float32)
        self.dir = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (NUM_SWORDS, 1))

        self.idx = np.arange(NUM_SWORDS, dtype=np.float32)
        self.phase = rng.uniform(0, 2 * math.pi, size=NUM_SWORDS).astype(np.float32)
        self.speed_factor = rng.uniform(0.75, 1.35, size=NUM_SWORDS).astype(np.float32)

        # Mode 1 (Lotus Ring)
        ring_band = np.floor((self.idx / NUM_SWORDS) * 4.0)
        self.lotus_radius = 115.0 + ring_band * 38.0 + rng.uniform(-7, 7, size=NUM_SWORDS).astype(np.float32)
        self.lotus_angle = (self.idx / NUM_SWORDS) * 2.0 * math.pi * 4.0 + ring_band * 0.35

        # Mode 2 (Dragon Trail)
        self.trail = deque(maxlen=180)
        for _ in range(180):
            self.trail.append(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        self.dragon_head = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # Mode 3 (Fibonacci Sphere)
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        y_s = 1.0 - (self.idx / float(NUM_SWORDS - 1)) * 2.0
        rad_s = np.sqrt(np.maximum(0.0, 1.0 - y_s * y_s))
        theta_s = golden_angle * self.idx
        self.sphere_base = np.stack(
            [np.cos(theta_s) * rad_s, y_s, np.sin(theta_s) * rad_s], axis=-1
        ).astype(np.float32)

        # Mode 4 (Ascending Skyward Array)
        self.ascend_x = rng.uniform(-640.0, 640.0, size=NUM_SWORDS).astype(np.float32)
        self.ascend_y = rng.uniform(-480.0, 480.0, size=NUM_SWORDS).astype(np.float32)
        self.ascend_z = rng.uniform(-420.0, 480.0, size=NUM_SWORDS).astype(np.float32)
        self.halo_alpha = 0.0

        # Background stars
        self.stars = np.stack(
            [
                rng.uniform(-900, 900, size=NUM_STARS),
                rng.uniform(-600, 600, size=NUM_STARS),
                rng.uniform(-200, 800, size=NUM_STARS),
            ],
            axis=-1,
        ).astype(np.float32)
        self.star_brightness = rng.uniform(55, 165, size=NUM_STARS).astype(np.float32)

        self.brightness = 0.85
        self.rebuild_sprites()
        self.sprite_halo = create_halo_sprite(rx=360, ry=60)
        self.time = 0.0

    def rebuild_sprites(self):
        self.sprite_sword = create_sword_sprite(
            length=86, thickness=30, streak_mode=False, brightness=self.brightness
        )
        self.sprite_streak = create_sword_sprite(
            length=124, thickness=22, streak_mode=True, brightness=self.brightness
        )

    def adjust_brightness(self, delta):
        new_val = round(max(0.35, min(1.30, self.brightness + delta)), 2)
        if new_val != self.brightness:
            self.brightness = new_val
            self.rebuild_sprites()

    def update(self, dt, mode, target_x, target_y):
        self.time += dt
        t = self.time

        target_halo = 1.0 if mode == MODE_ASCEND else 0.0
        self.halo_alpha += (target_halo - self.halo_alpha) * min(1.0, dt * 4.5)

        if mode == MODE_LOTUS:
            rot = t * 0.48
            breathe = 1.0 + 0.05 * np.sin(t * 2.4 + self.phase)
            ang = self.lotus_angle + rot
            r = self.lotus_radius * breathe

            tx = target_x + np.cos(ang) * r
            ty = target_y + np.sin(ang) * r
            tz = np.sin(ang * 3.0 + t * 2.0) * 18.0
            target_pos = np.stack([tx, ty, tz], axis=-1)

            force = (target_pos - self.pos) * 11.0
            self.vel = self.vel * 0.82 + force * dt
            self.pos += self.vel * dt

            radial = self.pos - np.array([target_x, target_y, 0.0], dtype=np.float32)
            norm = np.linalg.norm(radial, axis=-1, keepdims=True) + 1e-5
            desired_dir = radial / norm
            self.dir += (desired_dir - self.dir) * min(1.0, dt * 10.0)

        elif mode == MODE_DRAGON:
            wave_x = math.cos(t * 2.6) * 42.0
            wave_y = math.sin(t * 3.3) * 34.0
            wave_z = math.sin(t * 2.1) * 55.0
            desired_head = np.array([target_x + wave_x, target_y + wave_y, wave_z], dtype=np.float32)
            self.dragon_head += (desired_head - self.dragon_head) * min(1.0, dt * 11.0)
            self.trail.appendleft(self.dragon_head.copy())

            trail_arr = np.array(self.trail, dtype=np.float32)
            sample_indices = np.linspace(0, len(trail_arr) - 1, NUM_SWORDS).astype(np.int32)
            spine = trail_arr[sample_indices]

            swirl_r = 26.0 + 28.0 * (self.idx / NUM_SWORDS)
            swirl_ang = self.idx * 0.38 - t * 6.5
            offset = np.stack(
                [
                    np.cos(swirl_ang) * swirl_r * 0.6,
                    np.sin(swirl_ang) * swirl_r,
                    np.cos(swirl_ang + 1.2) * swirl_r,
                ],
                axis=-1,
            )
            target_pos = spine + offset

            force = (target_pos - self.pos) * 14.0
            self.vel = self.vel * 0.78 + force * dt
            self.pos += self.vel * dt

            speed = np.linalg.norm(self.vel, axis=-1, keepdims=True)
            valid = speed > 5.0
            vel_dir = np.where(valid, self.vel / (speed + 1e-5), self.dir)
            self.dir += (vel_dir - self.dir) * min(1.0, dt * 14.0)

        elif mode == MODE_SPHERE:
            radius = 175.0 + 10.0 * math.sin(t * 3.0)
            ay = t * 1.75
            ax = math.sin(t * 0.9) * 0.45

            cy, sy = math.cos(ay), math.sin(ay)
            cx, sx = math.cos(ax), math.sin(ax)

            x0, y0, z0 = self.sphere_base[:, 0], self.sphere_base[:, 1], self.sphere_base[:, 2]
            x1 = x0 * cy + z0 * sy
            z1 = -x0 * sy + z0 * cy
            y2 = y0 * cx - z1 * sx
            z2 = y0 * sx + z1 * cx

            rot_normals = np.stack([x1, y2, z2], axis=-1)
            target_pos = rot_normals * radius + np.array([target_x, target_y, 0.0], dtype=np.float32)

            force = (target_pos - self.pos) * 13.0
            self.vel = self.vel * 0.80 + force * dt
            self.pos += self.vel * dt

            up_axis = np.array([0.2, 1.0, 0.1], dtype=np.float32)
            up_axis /= np.linalg.norm(up_axis)
            tangent = np.cross(up_axis, rot_normals)
            t_norm = np.linalg.norm(tangent, axis=-1, keepdims=True) + 1e-5
            desired_dir = tangent / t_norm
            self.dir += (desired_dir - self.dir) * min(1.0, dt * 12.0)

        elif mode == MODE_ASCEND:
            ascend_speed = 290.0 * self.speed_factor
            self.ascend_y -= ascend_speed * dt

            wrapped = self.ascend_y < -480.0
            self.ascend_y = np.where(wrapped, self.ascend_y + 960.0, self.ascend_y)

            sway_x = self.ascend_x + np.sin(t * 1.8 + self.phase) * 14.0 + target_x * 0.25
            target_pos = np.stack([sway_x, self.ascend_y, self.ascend_z], axis=-1)

            self.pos[:, 0] += (target_pos[:, 0] - self.pos[:, 0]) * min(1.0, dt * 6.5)
            self.pos[:, 2] += (target_pos[:, 2] - self.pos[:, 2]) * min(1.0, dt * 6.5)
            self.pos[:, 1] = np.where(
                wrapped,
                self.ascend_y,
                self.pos[:, 1] + (self.ascend_y - self.pos[:, 1]) * min(1.0, dt * 12.0),
            )
            self.vel[:, 1] = -ascend_speed

            up_dir = np.tile(np.array([0.0, -1.0, 0.0], dtype=np.float32), (NUM_SWORDS, 1))
            self.dir += (up_dir - self.dir) * min(1.0, dt * 14.0)

        d_norm = np.linalg.norm(self.dir, axis=-1, keepdims=True) + 1e-5
        self.dir /= d_norm

    def render(self, screen, mode):
        screen.fill((3, 6, 14))

        # 1. Subtle background stars
        star_z = self.stars[:, 2] - CAM_Z
        star_scale = FOV / np.maximum(star_z, 40.0)
        sx = (self.stars[:, 0] * star_scale + WIDTH * 0.5).astype(np.int32)
        sy = (self.stars[:, 1] * star_scale + HEIGHT * 0.5).astype(np.int32)
        twinkle = 0.75 + 0.25 * np.sin(self.time * 3.0 + np.arange(NUM_STARS))
        for i in range(NUM_STARS):
            if 0 <= sx[i] < WIDTH and 0 <= sy[i] < HEIGHT:
                c = int(self.star_brightness[i] * twinkle[i])
                screen.set_at((sx[i], sy[i]), (int(c * 0.8), int(c * 0.92), c))

        # 2. Golden Celestial Halo (Mode 4)
        if self.halo_alpha > 0.02:
            halo_copy = self.sprite_halo.copy()
            pulse_scale = 1.0 + 0.03 * math.sin(self.time * 3.5)
            hw = int(halo_copy.get_width() * pulse_scale)
            hh = int(halo_copy.get_height() * pulse_scale)
            halo_scaled = pygame.transform.smoothscale(halo_copy, (hw, hh))
            halo_scaled.set_alpha(int(210 * min(1.0, self.halo_alpha)))
            screen.blit(
                halo_scaled,
                (WIDTH // 2 - hw // 2, int(HEIGHT * 0.13) - hh // 2),
            )

        # 3. Project 3D Swords to 2D Screen Space (sorted back-to-front with crisp RGBA)
        rel_z = self.pos[:, 2] - CAM_Z
        valid_mask = rel_z > 65.0
        safe_z = np.maximum(rel_z, 65.0)
        persp = FOV / safe_z

        proj_x = self.pos[:, 0] * persp + WIDTH * 0.5
        proj_y = self.pos[:, 1] * persp + HEIGHT * 0.5

        order = np.argsort(-rel_z)

        use_streak = mode == MODE_DRAGON
        base_sprite = self.sprite_streak if use_streak else self.sprite_sword

        for idx in order:
            if not valid_mask[idx]:
                continue
            px, py = proj_x[idx], proj_y[idx]
            scale = float(persp[idx]) * (0.95 if not use_streak else 1.05)
            scale = max(0.20, min(3.1, scale))

            if px < -160 or px > WIDTH + 160 or py < -160 or py > HEIGHT + 160:
                continue

            dx, dy = float(self.dir[idx, 0]), float(self.dir[idx, 1])
            angle_deg = -math.degrees(math.atan2(dy, dx))

            sprite = pygame.transform.rotozoom(base_sprite, angle_deg, scale)
            rect = sprite.get_rect(center=(int(px), int(py)))
            screen.blit(sprite, rect)


# ==========================================
# MAIN APPLICATION LOOP
# ==========================================
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Xianxia Flying Sword Swarm (Wan Jian Gui Zong)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)

    hand_ctrl = HandController()
    sim = SwordSwarmSimulation()

    manual_mode = None
    show_hud = True
    running = True

    while running:
        dt = min(0.05, clock.tick(FPS) / 1000.0)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_1:
                    manual_mode = MODE_LOTUS
                elif event.key == pygame.K_2:
                    manual_mode = MODE_DRAGON
                elif event.key == pygame.K_3:
                    manual_mode = MODE_SPHERE
                elif event.key == pygame.K_4:
                    manual_mode = MODE_ASCEND
                elif event.key == pygame.K_0:
                    manual_mode = None
                elif event.key == pygame.K_h:
                    show_hud = not show_hud
                elif event.key in (pygame.K_UP, pygame.K_EQUALS, pygame.K_PLUS):
                    sim.adjust_brightness(0.10)
                elif event.key in (pygame.K_DOWN, pygame.K_MINUS):
                    sim.adjust_brightness(-0.10)

        hand_ctrl.update()

        if hand_ctrl.detected:
            manual_mode = None
            active_mode = hand_ctrl.current_mode
            tx, ty = hand_ctrl.target_x, hand_ctrl.target_y
        else:
            active_mode = manual_mode if manual_mode is not None else hand_ctrl.current_mode
            mx, my = pygame.mouse.get_pos()
            tx = (mx - WIDTH * 0.5) * 0.9
            ty = (my - HEIGHT * 0.5) * 0.9

        sim.update(dt, active_mode, tx, ty)
        sim.render(screen, active_mode)

        if show_hud:
            status = f"MODE: {MODE_NAMES[active_mode]}  |  BRIGHTNESS: {int(sim.brightness * 100)}%  |  FPS: {int(clock.get_fps())}"
            controls = "Gestures: [5-Palm] Lotus | [2-Finger] Dragon | [Fist] Sphere | [Thumb+Index+Pinky] Ascend | Keys [1-4], [UP/DOWN] Glow, [H] HUD"
            screen.blit(font.render(status, True, (90, 230, 190)), (18, 16))
            screen.blit(font.render(controls, True, (170, 185, 200)), (18, 40))

            if hand_ctrl.preview_surface is not None:
                px = WIDTH - 226
                py = HEIGHT - 156
                pygame.draw.rect(screen, (40, 200, 145), (px - 2, py - 2, 214, 144), 1)
                screen.blit(hand_ctrl.preview_surface, (px, py))

        pygame.display.flip()

    hand_ctrl.close()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()