# AUIChat UI

React + Vite frontend for AUIChat. It talks to the API in `auichat/api.py` through two endpoints: `GET /health` and `POST /chat`.

## Run locally

```bash
npm ci
VITE_API_URL=http://localhost:8000 npm run dev
```

The API must allow the dev origin (`ALLOWED_ORIGINS=http://localhost:5173`, the default).

## Build

```bash
VITE_API_URL=https://<your-api-host> npm run build   # output in dist/
```

On Netlify, set `VITE_API_URL` under *Site configuration → Environment variables*. Build settings are in the root `netlify.toml`.
