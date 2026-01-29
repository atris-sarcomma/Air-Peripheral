import cv2
import numpy as np
import mediapipe as mp
import time
import mouse

# ================== Kalman Filter ==================
class Kalman2D:
    def __init__(self):
        self.x = np.zeros((4, 1))
        self.P = np.eye(4) * 500.0

        self.F = np.array([[1, 0, 1, 0],
                           [0, 1, 0, 1],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]], dtype=float)

        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]], dtype=float)

        self.R = np.eye(2) * 5.0
        self.Q = np.eye(4) * 0.01

    def update(self, z):
        z = np.array(z).reshape(2, 1)

        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

        return self.x[0, 0], self.x[1, 0]

# ================== MediaPipe ==================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    model_complexity=1,
    max_num_hands=1,
    min_detection_confidence=0.4,
    min_tracking_confidence=0.64
)

# ================== Screen ==================
SCREEN_W, SCREEN_H = 2560, 1440

# ================== State ==================
kalman = Kalman2D()
FREEZE_VELOCITY = 5000        # px/sec
PINCH_DOWN_PX = 30
PINCH_UP_PX = 35

clicking = False
cursor_frozen = False
prev_kx, prev_ky = None, None
prev_time = time.time()

DETECTION_PADDING = 120

# ================== Camera ==================
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

time.sleep(0.1)
ret, frame = cap.read()
time.sleep(0.1)
ret, frame = cap.read()
roi = cv2.selectROI("Select CONTROL ROI (ENTER)", frame, True)
cv2.destroyAllWindows()

cx, cy, cw, ch = roi
print("CONTROL ROI:", roi)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h_frame, w_frame, _ = frame.shape

    dx1 = max(0, cx - DETECTION_PADDING)
    dy1 = max(0, cy - DETECTION_PADDING)
    dx2 = min(w_frame, cx + cw + DETECTION_PADDING)
    dy2 = min(h_frame, cy + ch + DETECTION_PADDING)

    detect_roi = frame[dy1:dy2, dx1:dx2]
    wire_h, wire_w, _ = detect_roi.shape
    wireframe = np.zeros((wire_h, wire_w, 3), dtype=np.uint8)

    # ---------- Downscale for MediaPipe ----------
    small = cv2.resize(detect_roi, (0, 0), fx=0.5, fy=0.5)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]

        ix_d = hand.landmark[8].y * wire_w
        iy_d = hand.landmark[8].x * wire_h

        fx = dx1 + ix_d
        fy = dy1 + iy_d

        rx = (fx - cx) / cw
        ry = (fy - cy) / ch
        rx = np.clip(rx, 0.0, 1.0)
        ry = np.clip(ry, 0.0, 1.0)

        sx = rx * SCREEN_W
        sy = (1 - ry) * SCREEN_H

        kx, ky = kalman.update((sx, sy))

        now = time.time()
        dt = max(now - prev_time, 1e-6)

        if prev_kx is not None:
            velocity = np.hypot(kx - prev_kx, ky - prev_ky) / dt
        else:
            velocity = 0.0

        prev_kx, prev_ky = kx, ky
        prev_time = now

        cursor_frozen = velocity > FREEZE_VELOCITY and not clicking

        if not cursor_frozen:
            mouse.move(kx, ky, absolute=True)

        ix_w = hand.landmark[8].x * wire_w
        iy_w = hand.landmark[8].y * wire_h
        tx_w = hand.landmark[4].x * wire_w
        ty_w = hand.landmark[4].y * wire_h

        dist_px = np.hypot(ix_w - tx_w, iy_w - ty_w)

        if dist_px < PINCH_DOWN_PX and not clicking:
            mouse.press(button='left')
            clicking = True

        elif dist_px > PINCH_UP_PX and clicking:
            mouse.release(button='left')
            clicking = False

        for lm in hand.landmark:
            px = int(lm.x * wire_w)
            py = int(lm.y * wire_h)
            cv2.circle(wireframe, (px, py), 3, (255, 255, 255), -1)

        for c in mp_hands.HAND_CONNECTIONS:
            p1 = hand.landmark[c[0]]
            p2 = hand.landmark[c[1]]
            x1, y1 = int(p1.x * wire_w), int(p1.y * wire_h)
            x2, y2 = int(p2.x * wire_w), int(p2.y * wire_h)
            cv2.line(wireframe, (x1, y1), (x2, y2), (255, 255, 255), 1)

        print(
            f"Velocity: {velocity:7.1f} px/s | "
            f"Pinch dist: {dist_px:6.1f}px | "
            f"Frozen: {cursor_frozen} | "
            f"Clicking: {clicking}"
        )

    cv2.rectangle(frame, (cx, cy), (cx + cw, cy + ch), (0, 255, 0), 2)
    cv2.imshow("Camera", frame)
    cv2.imshow("Hand Wireframe", wireframe)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
