import socket
import pickle
import subprocess
import os
from cryptography.fernet import Fernet
import traceback
import threading
import psutil

ENCLAVE_PORT = 50051
BUFFER_SIZE = 4096

# For demo: key is generated on startup
FERNET_KEY = Fernet.generate_key()
with open("enclave_gesture.key", "wb") as f:
    f.write(FERNET_KEY)
fernet = Fernet(FERNET_KEY)

# Paths to your venv python executables
PY_GESTURE = r"venv_gesture\Scripts\python.exe"
PY_LIVENESS = r"venv310\Scripts\python.exe"

def enclave_main(request_obj):
    try:
        video_file = request_obj['video_file']
        image_file = request_obj['image_file']
        video_folder = request_obj.get('video_folder', 'shared')

        gesture_cmd = [PY_GESTURE, "gesture_batch.py", image_file]
        gesture_proc = subprocess.run(
            gesture_cmd, capture_output=True, text=True, cwd=os.getcwd()
        )
        gesture_out = gesture_proc.stdout.strip().splitlines()
        error_msg = ""
        try:
            gesture_label = gesture_out[0].replace("GESTURE: ", "").strip()
            video_used = gesture_out[1].replace("VIDEO: ", "").strip()
            gesture_result = gesture_out[-1].strip()
        except Exception as ex:
            gesture_label = video_used = "unknown"
            gesture_result = "FAIL"
            error_msg = f"Gesture script error: {ex} - Output: {gesture_proc.stdout.strip()}"

        liveness_result = ""
        if gesture_result == "PASS":
            liveness_cmd = [PY_LIVENESS, "liveness_batch.py", image_file]
            liveness_proc = subprocess.run(
                liveness_cmd, capture_output=True, text=True, cwd=os.getcwd()
            )
            liveness_result = liveness_proc.stdout.strip().splitlines()[-1]
            if "FAIL" in liveness_result and not error_msg:
                error_msg = liveness_proc.stdout.strip()
        else:
            liveness_result = "NA"

        passed = gesture_result == "PASS" and liveness_result == "PASS"
        process = psutil.Process()
        zkp = {
            "gesture": gesture_label,
            "video": video_used,
            "gesture_passed": gesture_result,
            "liveness_passed": liveness_result,
            "passed": passed,
            "error_msg": error_msg,
            "cpu_percent": process.cpu_percent(interval=None),
            "ram_mb": process.memory_info().rss / 1024**2
        }
        return {"status": "ok", "zkp": zkp}
    except Exception as e:
        return {
            "status": "fail",
            "zkp": {
                "error_msg": str(e) + "\n" + traceback.format_exc()
            }
        }

def handle_client(conn):
    try:
        data = b""
        while True:
            part = conn.recv(BUFFER_SIZE)
            if not part:
                break
            data += part
            if len(part) < BUFFER_SIZE:
                break
        request_obj = pickle.loads(data)
        zkp = enclave_main(request_obj)
        zkp_bytes = pickle.dumps(zkp)
        encrypted = fernet.encrypt(zkp_bytes)
        conn.sendall(encrypted)
    except Exception as e:
        print("Error in enclave_server:", e)
    finally:
        conn.close()

def main():
    print(f"ENCLAVE SERVER: Listening on port {ENCLAVE_PORT}")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("localhost", ENCLAVE_PORT))
    s.listen(10)
    while True:
        conn, addr = s.accept()
        t = threading.Thread(target=handle_client, args=(conn,))
        t.daemon = True
        t.start()

if __name__ == "__main__":
    main()
