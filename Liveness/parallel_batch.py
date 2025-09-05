import subprocess, os, csv, time, datetime, random, psutil
from multiprocessing import Process

video_folder = "shared"
output_files = ["step1_passed.jpg", "real_face.jpg"]
num_iterations = 1000
num_workers = 3
output_dir = "benchmarks"
os.makedirs(output_dir, exist_ok=True)
worker_names = ['A', 'B', 'C', 'D', 'E', 'F', 'G']

fieldnames = [
    "worker_id", "iteration", "start_time", "end_time", "elapsed_time", "success", "error_msg",
    "cpu_percent", "ram_mb", "gesture", "video", "output_file", "gesture_passed", "liveness_passed"
]

def run_benchmark(worker_id, num_iterations, output_dir):
    name = worker_names[worker_id] if worker_id < len(worker_names) else str(worker_id)
    output_csv = os.path.join(output_dir, f"benchmark_results_{name}.csv")
    process = psutil.Process(os.getpid())
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(1, num_iterations+1):
            cpu_percents = []
            ram_mbs = []
            def resource_monitor():
                while not finished[0]:
                    cpu_percents.append(process.cpu_percent(interval=0.1))
                    ram_mbs.append(process.memory_info().rss / 1024 / 1024)
                    time.sleep(0.1)
            import threading
            finished = [False]
            monitor_thread = threading.Thread(target=resource_monitor)
            monitor_thread.start()

            start_time = datetime.datetime.now()
            out_img = os.path.join(video_folder, random.choice(output_files))
            gesture_cmd = [
                r"venv_gesture\Scripts\python.exe", "gesture_batch.py",
                out_img
            ]
            gesture_proc = subprocess.run(gesture_cmd, capture_output=True, text=True)
            gesture_lines = gesture_proc.stdout.strip().splitlines()
            error_msg = ""
            try:
                gesture_label = gesture_lines[0].replace("GESTURE: ","").strip()
                video_used = gesture_lines[1].replace("VIDEO: ","").strip()
                gesture_result = gesture_lines[-1].strip()
            except Exception as ex:
                gesture_label = video_used = "unknown"
                gesture_result = "FAIL"
                error_msg = f"Gesture script error: {ex} - Output: {gesture_proc.stdout.strip()}"

            liveness_result = ""
            if gesture_result == "PASS":
                liveness_cmd = [
                    r"venv310\Scripts\python.exe", "liveness_batch.py",
                    out_img
                ]
                liveness_proc = subprocess.run(liveness_cmd, capture_output=True, text=True)
                liveness_result = liveness_proc.stdout.strip().splitlines()[-1]
                if "FAIL" in liveness_result and not error_msg:
                    error_msg = liveness_proc.stdout.strip()
            else:
                liveness_result = "NA"

            end_time = datetime.datetime.now()
            elapsed = (end_time - start_time).total_seconds()
            finished[0] = True
            monitor_thread.join()
            cpu_percent = round(sum(cpu_percents) / max(1, len(cpu_percents)), 2)
            ram_mb = round(max(ram_mbs) if ram_mbs else 0, 2)
            success = gesture_result == "PASS" and liveness_result == "PASS"

            writer.writerow({
                "worker_id": name,
                "iteration": i,
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "elapsed_time": elapsed,
                "success": success,
                "error_msg": error_msg,
                "cpu_percent": cpu_percent,
                "ram_mb": ram_mb,
                "gesture": gesture_label,
                "video": video_used,
                "output_file": os.path.basename(out_img),
                "gesture_passed": gesture_result,
                "liveness_passed": liveness_result
            })

            print(f"[Worker {name} | Iter {i}] Success: {success} | CPU: {cpu_percent}% | RAM: {ram_mb}MB | Gesture: {gesture_label} | Video: {video_used} | Gesture: {gesture_result} | Liveness: {liveness_result} | Error: {error_msg}")

    print(f"[Worker {name}] Done. Results in {output_csv}")

if __name__ == "__main__":
    workers = []
    for w in range(num_workers):
        p = Process(target=run_benchmark, args=(w, num_iterations, output_dir))
        p.start()
        workers.append(p)
    for p in workers:
        p.join()
    print(f"All {num_workers} workers completed. Results are in '{output_dir}/'.")
