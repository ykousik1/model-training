import os
import subprocess
import time
import logging

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("training_history.log", "a"),
        logging.StreamHandler()
    ]
)

class PentestAutonomousSystem:
    def __init__(self):
        self.stages = [
            "Data Collection & Cleaning",
            "Stage 1: Pre-training (Fluency)",
            "Instruction Augmentation",
            "Stage 2: Fine-Tuning (Reasoning)",
            "Evaluation & Benchmarking"
        ]
        self.current_cycle = 1

    def run_stage(self, name, command):
        logging.info(f"--- STARTING STAGE: {name} ---")
        start = time.time()
        try:
            # Use subprocess to run the scripts and stream output
            process = subprocess.Popen(
                ["python"] + command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            for line in process.stdout:
                print(line, end="")
            process.wait()
            
            if process.returncode != 0:
                logging.error(f"Stage {name} failed with exit code {process.returncode}")
                return False
                
            duration = (time.time() - start) / 60
            logging.info(f"--- COMPLETED STAGE: {name} (Duration: {duration:.2f} mins) ---")
            return True
        except Exception as e:
            logging.error(f"Error in stage {name}: {e}")
            return False

    def run_cycle(self):
        logging.info(f"========== STARTING AUTONOMOUS CYCLE {self.current_cycle} ==========")
        
        # 1. Expand Data (Scrape more NVD years)
        # We'll update collect_nvd.py to handle more years
        if not self.run_stage("Data Expansion", ["collect_nvd.py", "--all"]):
            return
            
        # 2. Preprocess
        if not self.run_stage("Data Consolidation", ["preprocess_corpus.py"]):
            return

        # 3. Pre-training (Increase steps for this cycle)
        # We'll train for 2000 steps per cycle to ensure fluency
        if not self.run_stage("Stage 1 Pre-training", ["train.py", "--steps", "2000"]):
            return

        # 4. SFT (Instruction Following)
        if not self.run_stage("Stage 2 Fine-Tuning", ["train_sft.py"]):
            return

        # 5. Evaluate
        if not self.run_stage("Evaluation", ["inference.py"]):
            return

        logging.info(f"========== COMPLETED AUTONOMOUS CYCLE {self.current_cycle} ==========")
        self.current_cycle += 1

    def start(self):
        logging.info("PentestAI Autonomous Trainer Started. Initializing GPU...")
        while True:
            self.run_cycle()
            logging.info("Sleeping for 60 seconds before next autonomous cycle...")
            time.sleep(60)

if __name__ == "__main__":
    system = PentestAutonomousSystem()
    system.start()
