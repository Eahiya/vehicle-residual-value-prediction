# Streamlit app by default; run the API with:
#   docker run -p 8000:8000 vrv uvicorn api.main:app --host 0.0.0.0 --port 8000
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY vrv/ vrv/
COPY api/ api/
COPY app/ app/
COPY static/ static/
COPY streamlit_app.py .
COPY .streamlit/ .streamlit/
COPY models/ models/
COPY reports/ reports/
COPY sql/ sql/
COPY data/processed/ data/processed/

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501 8000
HEALTHCHECK --interval=30s --timeout=5s CMD ["python", "-m", "vrv.healthcheck"]
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
