"""
Root launcher for CareerPulse AI Studio.
Allows running `python web_app.py` directly from workspace root.
"""
import os
import sys

# Ensure inner directory is in sys.path and is cwd
inner_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Career-Recommendations-main")
if os.path.exists(inner_dir):
    sys.path.insert(0, inner_dir)
    os.chdir(inner_dir)

from web_app import app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_app:app", host="0.0.0.0", port=8000, reload=True)
