import cv2
import mediapipe as mp
import numpy as np
import math
import random

# ---------- MediaPipe ----------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

# ---------- Particle Sphere ----------
num_particles = 350
particles = []

for _ in range(num_particles):
    theta = random.uniform(0, 2 * math.pi)
    r = random.uniform(0.3, 1.0)
    speed = random.uniform(0.003, 0.012)
    particles.append([theta, r, speed])

radius = 120
target_radius = 120

trail_layer = None  # stores trails


# ---------- Glow ----------
def draw_glow_circle(img, center, radius, color):
    overlay = img.copy()

    for i in range(6, 0, -1):
        alpha = 0.04 * i
        cv2.circle(overlay, center, int(radius + i * 6), color, 2)
        img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

    return img


# ---------- Main Loop ----------
while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape
    center = (w // 2, h // 2)

    # create trail canvas once
    if trail_layer is None:
        trail_layer = np.zeros_like(img)

    # fade trails slowly
    trail_layer = cv2.addWeighted(trail_layer, 0.90,
                                  np.zeros_like(trail_layer), 0.10, 0)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    # ----- Gesture -----
    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)

            lm = hand.landmark
            x1, y1 = int(lm[4].x * w), int(lm[4].y * h)
            x2, y2 = int(lm[8].x * w), int(lm[8].y * h)

            distance = math.hypot(x2 - x1, y2 - y1)
            target_radius = np.clip(distance * 1.3, 60, 320)

    # smooth resize
    radius += (target_radius - radius) * 0.15

    # glow sphere
    img = draw_glow_circle(img, center, int(radius), (255, 180, 0))

    # ----- Particles + Trails -----
    for p in particles:
        theta, r, speed = p
        theta += speed
        p[0] = theta

        x = int(center[0] + radius * r * math.cos(theta))
        y = int(center[1] + radius * r * math.sin(theta))

        # draw trail
        cv2.circle(trail_layer, (x, y), 2, (255, 200, 0), -1)

        # bright particle
        cv2.circle(img, (x, y), 2, (255, 255, 0), -1)

    # combine trails with frame
    img = cv2.add(img, trail_layer)

    cv2.imshow("Cyberpunk Hologram Sphere", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()