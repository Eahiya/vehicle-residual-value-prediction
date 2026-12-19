"""Container healthcheck: exit 0 if either the Streamlit app or the API answers."""
import sys
import urllib.request

for url in ("http://localhost:8501/_stcore/health", "http://localhost:8000/health"):
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            if r.status == 200:
                sys.exit(0)
    except Exception:
        pass
sys.exit(1)
