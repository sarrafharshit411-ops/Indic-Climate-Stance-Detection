# Deploying the inference service

Run `python -m uvicorn deployment.app:app --host 127.0.0.1 --port 7860` from the project root. The browser UI is served at /, the model health check at /health, and OpenAPI documentation at /docs. POST JSON to /predict or /predict/batch. POST UTF-8 CSV bytes to /predict/csv.

The Dockerfile packages the compact trained CPU checkpoint with the same inference UI and API. The research dashboard, training controls and original datasets stay local. Use only trusted project model artifacts.

For a free Render web service, connect an authorized Git repository and apply render.yaml. Include Dockerfile, .dockerignore, render.yaml, deployment/, backend/submission.py and models/production/portable.joblib. Sign in to Render and select the Free plan. Verify /health, /docs, one prediction and a CSV export at the assigned URL before publishing the link. Free instances may sleep after 15 minutes idle. [Render free services](https://render.com/docs/free)

The live public URL and container build remain to be verified.

## React frontend build

Run npm ci, npm run check and npm run build from frontend/web. Vite builds into deployment/web. The deployment service serves that frontend on the same origin as its API. Include deployment/web in the Render deployment. The built assets already exist in the workspace.
