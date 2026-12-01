"""Start the local app:  python run.py [--demo] [--port 8000] [--no-browser]"""
import argparse
import os
import threading
import time
import webbrowser

p = argparse.ArgumentParser(description="Indic NMT local web app")
p.add_argument("--port", type=int, default=8000)
p.add_argument("--demo", action="store_true", help="UI test mode: no model is downloaded, output is placeholder text")
p.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
a = p.parse_args()

if a.demo:
    os.environ["NMT_DEMO"] = "1"

import uvicorn  # noqa: E402  (after NMT_DEMO is set)

url = f"http://127.0.0.1:{a.port}"
if not a.no_browser:
    threading.Thread(target=lambda: (time.sleep(1.5), webbrowser.open(url)), daemon=True).start()
print(f"\n  Indic NMT is starting at {url}  (press Ctrl+C to stop)\n")
uvicorn.run("app.main:app", host="127.0.0.1", port=a.port, log_level="warning")
