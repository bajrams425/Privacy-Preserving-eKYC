import streamlit as st
import cv2
import tensorflow as tf
import numpy as np
import pickle
import os

model_path='liveness.model'
le_path='label_encoder.pickle'
encodings='encoded_faces.pickle'
detector_folder='face_detector'
confidence=0.5
args = {'model':model_path, 'le':le_path, 'detector':detector_folder, 
	'encodings':encodings, 'confidence':confidence}

# load the encoded faces and names
with open(args['encodings'], 'rb') as file:
	encoded_data = pickle.loads(file.read())

# load our serialized face detector from disk
proto_path = os.path.sep.join([args['detector'], 'deploy.prototxt'])
caffemodel_path = os.path.sep.join([args['detector'], 'res10_300x300_ssd_iter_140000.caffemodel'])
detector_net = cv2.dnn.readNetFromCaffe(proto_path, caffemodel_path)
	
# load the liveness detector model and label encoder from disk
liveness_model = tf.keras.models.load_model(args['model'])
le = pickle.loads(open(args['le'], 'rb').read())

st.title("Step 2: Face Liveness Detection")

img_path = os.path.join("shared", "step1_passed.jpg")
if not os.path.exists(img_path):
    st.warning("No input image found. Please complete the gesture check first!")
else:
    frame = cv2.imread(img_path)
    st.image(frame, channels="BGR", caption="Image from gesture step")
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300,300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    detector_net.setInput(blob)
    detections = detector_net.forward()
    found = False
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > args['confidence']:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype('int')
            startX = max(0, startX-20)
            startY = max(0, startY-20)
            endX = min(w, endX+20)
            endY = min(h, endY+20)
            face = frame[startY:endY, startX:endX]
            try:
                face = cv2.resize(face, (32,32))
            except:
                st.error("No face found or image error.")
                break
            name = 'Unknown'
            face_arr = face.astype('float') / 255.0
            face_arr = tf.keras.preprocessing.image.img_to_array(face_arr)
            face_arr = np.expand_dims(face_arr, axis=0)
            preds = liveness_model.predict(face_arr)[0]
            j = np.argmax(preds)
            label_name = le.classes_[j]
            st.write(f"Liveness prediction: **{label_name}** (prob: {preds[j]:.3f})")
            color = (0, 255, 0) if label_name == 'real' else (0, 0, 255)
            cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
            st.image(frame, channels="BGR")
            if label_name == "real":
                st.success("Liveness check PASSED ✅")
            else:
                st.error("Fake detected! ❌")
            found = True
            break
    if not found:
        st.error("No face detected above confidence threshold.")
