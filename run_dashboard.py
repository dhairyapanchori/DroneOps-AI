"""
run_dashboard.py
────────────────
python main.py          ← train first (saves 5 .pth files)
python run_dashboard.py ← visualise
"""
import sys, os
sys.path.append(os.path.dirname(__file__))
from visualization.swarm_dashboard import SwarmDashboard

if __name__ == "__main__":
    SwarmDashboard().run(num_episodes=20, pause=0.04)
