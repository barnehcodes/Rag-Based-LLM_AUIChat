# Deployment

The setup costs nothing to run:

| Part | Where | Notes |
|---|---|---|
| UI | Netlify (free plan) | Static build of `ui/` |
| API | Docker on an always-on home machine | Exposed with Tailscale Funnel |
| Vector database | Qdrant Cloud (free tier) | Kept active by the API health check |
| LLM | Gemini API (free tier) | Rate limits apply |

No credit card is attached to any of these, so there are no surprise bills. The trade-off is that the API is down whenever the home machine is. The UI handles that with an "offline" notice.

## 1. Index the documents (once)

On any machine with the repo and a filled-in `.env`:

```bash
pip install -e .
python -m auichat ingest
```

Re-run it when documents in `data/raw/` change.

## 2. Run the API on the server

```bash
git clone https://github.com/barnehcodes/Rag-Based-LLM_AUIChat.git
cd Rag-Based-LLM_AUIChat
cp .env.example .env   # fill in the keys; set ALLOWED_ORIGINS to the Netlify URL
chmod 600 .env
docker compose up -d --build
curl localhost:8000/health
```

The container:
- runs as a non-root user with a read-only filesystem and no Linux capabilities
- only listens on `127.0.0.1:8000`
- restarts automatically unless stopped
- calls `/health` every 5 minutes. That health check queries Qdrant, which keeps the free-tier cluster from being paused for inactivity.

## 3. Expose it with Tailscale Funnel

```bash
sudo tailscale funnel --bg 8000
tailscale funnel status   # shows the public https://<machine>.<tailnet>.ts.net URL
```

Funnel can only use ports 443, 8443 and 10000, and a port can't be private (`tailscale serve`) and public at the same time; the last command wins. If the machine already serves something on 443, check `tailscale serve status` first and use a free port instead, for example `sudo tailscale funnel --bg --https=8443 8000`. The URL then ends in `:8443`.

The first time, Tailscale asks you to enable HTTPS certificates and Funnel for the tailnet in the admin console. Funnel terminates TLS on the machine itself and hides its IP address. To stop exposing the API, run `sudo tailscale funnel --https=443 off`.

The API trusts the `X-Forwarded-For` header from Funnel for per-IP rate limiting (`RATE_LIMIT_PER_MINUTE`, default 10). That's safe only because the port is bound to localhost. Don't publish port 8000 any other way.

## 4. Deploy the UI on Netlify

1. In Netlify, choose **Add new site → Import an existing project** and pick this repository. The build settings come from `netlify.toml`.
2. Under **Site configuration → Environment variables**, add `VITE_API_URL=https://<machine>.<tailnet>.ts.net`.
3. Deploy, then add the site URL (e.g. `https://auichat.netlify.app`) to `ALLOWED_ORIGINS` in the server's `.env` and run `docker compose up -d` again.

The free plan is credit based: each production deploy and each GB of bandwidth uses credits. `netlify.toml` skips builds for commits that don't touch `ui/`.

## Updating

```bash
git pull
docker compose up -d --build
```

Dependabot opens monthly PRs for Python, npm, Docker and GitHub Actions updates. CI runs lint, tests, `npm audit` and a UI build on every PR.
