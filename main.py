"""
Root launcher for CareerPulse Terminal Application.
Allows running `python main.py` directly from workspace root.
"""
import os
import sys

inner_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Career-Recommendations-main")
if os.path.exists(inner_dir):
    sys.path.insert(0, inner_dir)
    os.chdir(inner_dir)

from main import CareerSystemApp

if __name__ == "__main__":
    app = CareerSystemApp()
    app.run()
