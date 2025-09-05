import sys, cv2, mediapipe as mp, numpy as np, collections, os, random

# All gestures and their videos
GESTURES = {
    "Raise your hand": ["raise_hand.mp4"],
    "Smile": ["smile.mp4", "ai_smile.mp4"],  # Smile has two possible videos
    "Nod your head": ["nod.mp4"]
}

video_folder = "shared"
output_image = sys.argv[1] if len(sys.argv) > 1 else os.path.join(video_folder, "step1_passed.jpg")

# Randomly select gesture
gesture = random.choice(list(GESTURES.keys()))
# For smile, randomly select between smile.mp4 and ai_smile.mp4
video_choice = random.choice(GESTURES[gesture])

video_path = os.path.join(video_folder, video_choice)

print(f"GESTURE: {gesture}")
print(f"VIDEO: {video_choice}")

def is_open_palm(hand_landmarks):
    finger_tips = [8, 12, 16, 20]
    for tip in finger_tips:
        if hand_landmarks.landmark[tip].y > hand_landmarks.landmark[tip - 2].y:
            return False
    return True

def detect_smile(landmarks):
    left = landmarks.landmark[61]
    right = landmarks.landmark[291]
    top = landmarks.landmark[13]
    bottom = landmarks.landmark[14]
    mouth_width = np.linalg.norm([right.x - left.x, right.y - left.y])
    mouth_height = np.linalg.norm([top.x - bottom.x, top.y - bottom.y])
    ratio = mouth_width / mouth_height if mouth_height > 0 else 0
    return ratio > 2.1 and mouth_height > 0.025

cap = cv2.VideoCapture(video_path)
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_pose = mp.solutions.pose
hands = mp_hands.Hands()
face_mesh = mp_face.FaceMesh()
pose = mp_pose.Pose()
gesture_detected = False
frame_num = 0
nose_y_history = collections.deque(maxlen=10)
frame_to_save = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret or frame_num > 120:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if gesture == "Raise your hand":
        results = hands.process(rgb)
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                if is_open_palm(hand_landmarks):
                    gesture_detected = True
                    frame_to_save = frame.copy()
                    break
    elif gesture == "Smile":
        results = face_mesh.process(rgb)
        if results.multi_face_landmarks:
            for landmarks in results.multi_face_landmarks:
                if detect_smile(landmarks):
                    gesture_detected = True
                    frame_to_save = frame.copy()
                    break
    elif gesture == "Nod your head":
        pose_results = pose.process(rgb)
        if pose_results.pose_landmarks:
            nose_y = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE].y
            nose_y_history.append(nose_y)
            if len(nose_y_history) == nose_y_history.maxlen:
                delta = max(nose_y_history) - min(nose_y_history)
                if delta > 0.05:
                    gesture_detected = True
                    frame_to_save = frame.copy()
    frame_num += 1
    if gesture_detected:
        break

cap.release()
if gesture_detected and frame_to_save is not None:
    cv2.imwrite(output_image, frame_to_save)
    print("PASS")
else:
    print("FAIL")
