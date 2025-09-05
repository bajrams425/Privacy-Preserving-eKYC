import time
import os
import csv
import random
import threading
from datetime import datetime
from multiprocessing import Process, Lock
import psutil
from host_client import run_gesture_liveness_remote

# ==== SETTINGS ====
video_folder = "shared"
output_csv = "benchmark_sgx_gesture_results_multi.csv"
num_iterations = 1000   # per worker
num_workers = 3
videos = ["smile.mp4", "ai_smile.mp4", "nod.mp4", "raise_hand.mp4"]
images = ["step1_passed.jpg", "real_face.jpg"]
# ==================

fieldnames = [
    "worker_id", "iteration", "video_used", "image_used", "gesture",
    "gesture_passed", "liveness_passed", "passed", "error_msg",
    "start_time", "end_time", "elapsed_time",
    "cpu_percent_avg", "ram_mb_peak"
]

def sample_resources(stop_flag, cpu_samples, ram_samples, proc):
    proc.cpu_percent(interval=None)  # prime
    while not stop_flag["stop"]:
        cpu_samples.append(proc.cpu_percent(interval=0.1))
        ram_samples.append(proc.memory_info().rss / 1024**2)

def worker_func(worker_id, num_iterations, lock):
    proc = psutil.Process(os.getpid())

    for i in range(num_iterations):
        video = random.choice(videos)
        image = random.choice(images)

        row = {
            "worker_id": worker_id,
            "iteration": i + 1,
            "video_used": video,
            "image_used": image,
        }

        # start resource monitor
        cpu_samples, ram_samples = [], []
        stop_flag = {"stop": False}
        mon = threading.Thread(target=sample_resources, args=(stop_flag, cpu_samples, ram_samples, proc))
        mon.daemon = True
        mon.start()

        start_dt = datetime.now()
        row["start_time"] = start_dt.isoformat()
        t0 = time.perf_counter()

        try:
            result = run_gesture_liveness_remote(video, image, video_folder)
            zkp = result.get("zkp") if isinstance(result, dict) else result
            row["gesture"] = zkp.get("gesture")
            row["gesture_passed"] = zkp.get("gesture_passed")
            row["liveness_passed"] = zkp.get("liveness_passed")
            row["passed"] = zkp.get("passed")
            row["error_msg"] = zkp.get("error_msg")
        except Exception as e:
            row["gesture"] = row["gesture_passed"] = row["liveness_passed"] = None
            row["passed"] = None
            row["error_msg"] = str(e)

        t1 = time.perf_counter()
        end_dt = datetime.now()
        row["end_time"] = end_dt.isoformat()
        row["elapsed_time"] = t1 - t0

        # stop monitor and summarize
        stop_flag["stop"] = True
        mon.join()
        row["cpu_percent_avg"] = round(sum(cpu_samples) / max(1, len(cpu_samples)), 2)
        row["ram_mb_peak"] = round(max(ram_samples) if ram_samples else (proc.memory_info().rss / 1024**2), 2)

        # write to shared CSV
        with lock:
            with open(output_csv, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writerow(row)

        print(f"[Worker {worker_id}] {i+1}/{num_iterations} | passed={row['passed']} | cpu_avg={row['cpu_percent_avg']}% | ram_peak={row['ram_mb_peak']}MB")

def main():
    # create fresh CSV with header once
    if os.path.exists(output_csv):
        os.remove(output_csv)
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    lock = Lock()
    procs = []
    for w in range(num_workers):
        p = Process(target=worker_func, args=(w, num_iterations, lock))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()

    print(f"All {num_workers} workers done. Results -> {output_csv}")

if __name__ == "__main__":
    main()
