from flask import Flask, Response, render_template_string
import cv2
import mediapipe as mp
import numpy as np
import math
import random

app = Flask(__name__)

# ---------------- MediaPipe Setup ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# ---------------- Particle Sphere ----------------
particles = []
for _ in range(250):
    theta = random.uniform(0, 2 * math.pi)
    r = random.uniform(0.3, 1.0)
    speed = random.uniform(0.003, 0.01)
    particles.append([theta, r, speed])

radius = 120
target_radius = 120


# ---------------- Frame Generator ----------------
def generate_frames():
    global radius, target_radius

    while True:
        success, img = cap.read()
        if not success:
            break

        img = cv2.flip(img, 1)
        h, w, _ = img.shape
        center = (w // 2, h // 2)

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        # ----- Gesture Detection -----
        if results.multi_hand_landmarks:
            for hand in results.multi_hand_landmarks:
                lm = hand.landmark

                x1, y1 = int(lm[4].x * w), int(lm[4].y * h)
                x2, y2 = int(lm[8].x * w), int(lm[8].y * h)

                distance = math.hypot(x2 - x1, y2 - y1)
                target_radius = np.clip(distance * 1.3, 60, 300)

        # smooth animation
        radius += (target_radius - radius) * 0.15

        # ----- Draw particles -----
        for p in particles:
            theta, r, speed = p
            theta += speed
            p[0] = theta

            x = int(center[0] + radius * r * math.cos(theta))
            y = int(center[1] + radius * r * math.sin(theta))

            cv2.circle(img, (x, y), 2, (255, 255, 0), -1)

        # Encode frame for browser
        _, buffer = cv2.imencode(".jpg", img)
        frame = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )


# ---------------- Web Routes ----------------
@app.route("/")
def index():
    return render_template_string("""
    <html>
    <head>
        <title>Gesture Hologram</title>
    </head>
    <body style="background:black;text-align:center;">
        <h2 style="color:cyan;">Gesture Hologram Sphere</h2>
        <img src="/video" width="720">
    </body>
    </html>
    """)


@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ---------------- Run Server ----------------
if __name__ == "__main__":
    app.run(debug=True)