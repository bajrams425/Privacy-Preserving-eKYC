import socket
import pickle
from cryptography.fernet import Fernet
import os

PROTOCOL_PORT = 50050
BUFFER_SIZE = 4096

FERNET_KEY = None
with open("enclave_gesture.key", "rb") as f:
    FERNET_KEY = f.read()
fernet = Fernet(FERNET_KEY)

def run_gesture_liveness_remote(video_file, image_file, video_folder="shared"):
    # Package the request
    request_obj = {
        "video_file": video_file,
        "image_file": image_file,
        "video_folder": video_folder
    }
    serialized = pickle.dumps(request_obj)
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect(("localhost", PROTOCOL_PORT))
    s.sendall(serialized)
    # Get response (encrypted)
    data = b""
    while True:
        part = s.recv(BUFFER_SIZE)
        if not part:
            break
        data += part
        if len(part) < BUFFER_SIZE:
            break
    s.close()
    decrypted = fernet.decrypt(data)
    zkp = pickle.loads(decrypted)
    return zkp

# Optional: CLI test
if __name__ == "__main__":
    video_file = "smile.mp4"
    image_file = "step1_passed.jpg"
    res = run_gesture_liveness_remote(video_file, image_file)
    print(res)
