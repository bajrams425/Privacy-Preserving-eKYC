import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import random
import tempfile
import collections

# --- Hand gesture classifier (kinivi-style, minimal) ---
def is_open_palm(hand_landmarks):
    # Simple logic: all fingers (except thumb) are extended
    finger_tips = [8, 12, 16, 20]
    for tip in finger_tips:
        # If tip is below pip (y higher in image == smaller value)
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
    return ratio > 2.1 and mouth_height > 0.025  # tune as needed

st.title("Gesture Liveness Demo (Hand, Smile, Nod)")
GESTURES = ["Raise your hand", "Smile", "Nod your head"]
challenge = st.session_state.get("challenge", None)
if not challenge:
    challenge = random.choice(GESTURES)
    st.session_state.challenge = challenge

st.header(f"Your Challenge: {challenge}")

uploaded_file = st.file_uploader("Upload a short .mp4 video doing the challenge", type=["mp4"])
if uploaded_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    cap = cv2.VideoCapture(tfile.name)

    mp_hands = mp.solutions.hands
    mp_face = mp.solutions.face_mesh
    mp_pose = mp.solutions.pose
    hands = mp_hands.Hands()
    face_mesh = mp_face.FaceMesh()
    pose = mp_pose.Pose()

    gesture_detected = False
    frame_num = 0
    nose_y_history = collections.deque(maxlen=10)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame_num > 120:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if challenge == "Raise your hand":
            results = hands.process(rgb)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    palm_open = is_open_palm(hand_landmarks)
                    wrist_y = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST].y
                    st.write(f"Wrist_y: {wrist_y:.2f}, Open palm: {palm_open}")
                    if palm_open and wrist_y < 0.8:
                        gesture_detected = True
                        break
            # Use pose to locate right wrist, then hand landmarks to verify open palm
            pose_results = pose.process(rgb)
            if pose_results.pose_landmarks:
                # Get right wrist coords
                right_wrist = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_WRIST]
                results = hands.process(rgb)
                if results.multi_hand_landmarks:
                    for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                        label = handedness.classification[0].label
                        wrist_y = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST].y
                        # Only "Right" hand, and wrist is at least mid-image (tweak as needed)
                        if label == "Right" and is_open_palm(hand_landmarks) and wrist_y < 0.7:
                            gesture_detected = True
                            break

        elif challenge == "Smile":
            results = face_mesh.process(rgb)
            if results.multi_face_landmarks:
                for landmarks in results.multi_face_landmarks:
                    if detect_smile(landmarks):
                        gesture_detected = True
                        break

        elif challenge == "Nod your head":
            pose_results = pose.process(rgb)
            if pose_results.pose_landmarks:
                nose_y = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE].y
                nose_y_history.append(nose_y)
                if len(nose_y_history) == nose_y_history.maxlen:
                    delta = max(nose_y_history) - min(nose_y_history)
                    if delta > 0.05:
                        gesture_detected = True

        st.image(frame, channels="BGR")
        frame_num += 1
        if gesture_detected:
            break

    cap.release()
    if gesture_detected:
        st.success("Correct gesture detected! ✅")
    else:
        st.error("Gesture not detected. ❌")
