# Contextual News Web

This directory contains the React frontend for Contextual News. It lets a reader choose or write an interest profile, save that profile in the browser, request a newsletter from the FastAPI backend, and render the returned Markdown.

## Prerequisites

- Node.js `^20.19.0` or `>=22.12.0`
- The Contextual News API running locally on port 8000

## Run locally

Install the locked dependencies and start Vite:

```bash
npm ci
npm run dev
```

Then open [http://localhost:5173](http://localhost:5173). By default, the frontend sends generation requests to `http://localhost:8000`.
Vite is configured to stop if port 5173 is occupied because that is the origin allowed by the backend's local CORS policy.

To use a backend at another address, set a base URL without the `/generate` path:

```bash
VITE_API_BASE_URL=http://localhost:9000 npm run dev
```

The backend must allow the frontend's origin in its CORS configuration.

## Commands

| Command | Purpose |
| --- | --- |
| `npm run dev` | Start the development server with hot reload. |
| `npm run lint` | Check JavaScript and JSX with ESLint. |
| `npm run build` | Create an optimized production build in `dist/`. |
| `npm run preview` | Serve the production build locally. |

The saved interest profile stays in browser `localStorage`. Generated newsletters are returned by the backend and are not persisted by the frontend.
