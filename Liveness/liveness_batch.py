# liveness_batch.py
import sys, cv2, tensorflow as tf, numpy as np, pickle, os

image_path = sys.argv[1]
model_path='liveness.model'
le_path='label_encoder.pickle'
encodings='encoded_faces.pickle'
detector_folder='face_detector'
confidence=0.5
args = {'model':model_path, 'le':le_path, 'detector':detector_folder, 
	'encodings':encodings, 'confidence':confidence}

with open(args['encodings'], 'rb') as file:
	encoded_data = pickle.loads(file.read())
proto_path = os.path.sep.join([args['detector'], 'deploy.prototxt'])
caffemodel_path = os.path.sep.join([args['detector'], 'res10_300x300_ssd_iter_140000.caffemodel'])
detector_net = cv2.dnn.readNetFromCaffe(proto_path, caffemodel_path)
liveness_model = tf.keras.models.load_model(args['model'])
le = pickle.loads(open(args['le'], 'rb').read())

frame = cv2.imread(image_path)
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
            print("FAIL")
            exit(1)
        face_arr = face.astype('float') / 255.0
        face_arr = tf.keras.preprocessing.image.img_to_array(face_arr)
        face_arr = np.expand_dims(face_arr, axis=0)
        preds = liveness_model.predict(face_arr)[0]
        j = np.argmax(preds)
        label_name = le.classes_[j]
        if label_name == "real":
            print("PASS")
            found = True
        else:
            print("FAIL")
        break
if not found:
    print("FAIL")
