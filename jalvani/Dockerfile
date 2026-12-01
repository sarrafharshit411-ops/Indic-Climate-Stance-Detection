FROM python:3.12-slim
WORKDIR /app
COPY deployment/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY deployment/app.py deployment/index.html deployment/
COPY deployment/web deployment/web
COPY backend/submission.py backend/
COPY models/production/portable.joblib models/production/
USER 1000
ENV PORT=7860
CMD ["sh","-c","exec python -m uvicorn deployment.app:app --host 0.0.0.0 --port \"$PORT\""]
