# Frontend Performance & Responsive Verification Log

> [!NOTE]
> Local `vite preview` measurements reflect localhost serving without CDN latency or hosting cold starts and **will differ from the deployed site**.

## Lighthouse Measurements (Production Preview `http://localhost:4173`)

- **Date**: 2026-12-05
- **Method**: CLI `npx lighthouse http://localhost:4173` against `npm run preview -- --port 4173 --strictPort` with FastAPI backend running on `127.0.0.1:8000`
- **Chrome flags**: `--headless=new --no-sandbox`
- **Settings**: Default Lighthouse Mobile throttling (4x CPU slowdown, Slow 4G network) and `--preset=desktop`

### Before Fixes (Production Preview Baseline)

| Profile | Performance | Accessibility | Best Practices | SEO | FCP | LCP | TBT | CLS | Speed Index | Console Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mobile (default) | 77 | 100 | 96 | 82 | 0.8 s | 2.7 s | 280 ms | 0.258 | 1.3 s | 1 (`404` on `POST /api/v1/simulate`) |
| Desktop (`--preset=desktop`) | 79 | 100 | 96 | 82 | 0.2 s | 0.6 s | 0 ms | 0.515 | 0.4 s | 1 (`404` on `POST /api/v1/simulate`) |

Observed root causes in baseline preview:
1. **Console error (`Best Practices 96`)**: `Failed to load resource: the server responded with a status of 404 (Not Found)` on `POST http://localhost:4173/api/v1/simulate` because an earlier `uvicorn` process without `/api/v1/simulate` was still bound to port `8000`.
2. **SEO (`82`)**: missing `<meta name="description">` and missing `frontend/public/robots.txt` (SPA fallback returned `index.html`).
3. **LCP delay & CLS (`0.258` mobile / `0.515` desktop)**:
   - `LandingPage` was lazy-loaded behind `<RouteFallback />`, delaying hero `<h1>` paint and causing initial route replacement shift (`0.129`).
   - `.page-fade` started at `opacity: 0`, holding `<h1>` invisible during fade-in.
   - `ColdStartBanner` flashed above `<main>` at `1200 ms` on throttled Mobile `/ready` checks and disappeared once ready (`2 × 0.129` CLS).
   - `.trust-item` skeleton height (`2.1rem`) differed from loaded multi-line content height.
4. **Accessibility audit flag (`label-content-name-mismatch`)**: `<NavLink className="brand">` `aria-label="MachineWatch home"` omitted visible subtitle text.

### After Fixes (Updated Production Preview)

| Profile | Performance | Accessibility | Best Practices | SEO | FCP | LCP | TBT | CLS | Speed Index | Console Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mobile (default) | 89 | 100 | 100 | 100 | 0.8 s | 0.8 s | 450 ms | 0 | 1.3 s | 0 |
| Desktop (`--preset=desktop`) | 100 | 100 | 100 | 100 | 0.2 s | 0.2 s | 0 ms | 0 | 0.4 s | 0 |

*(Note: Under simulated 4x mobile CPU throttling, `total-blocking-time` varies between runs with React hydration — `90 ms` vs `450 ms`; CLS is `0` with `0` layout shifts recorded on both mobile and desktop.)*

## Production `dist/` Chunk Sizes (`npm run build`)

- `dist/index.html`: `2.33 kB` (`0.82 kB` gzip)
- `dist/assets/index-DAus6kSX.css`: `19.70 kB` (`4.59 kB` gzip; budget `< 25 KB` gzip)
- `dist/assets/inter-latin-wght-normal-Dx4kXJAl.woff2`: `48.25 kB` (preloaded latin variable font)
- `dist/assets/jetbrains-mono-latin-wght-normal-B9CIFXIH.woff2`: `40.40 kB` (latin variable font)
- `dist/assets/RiskBadge-mUr7_Uxn.js`: `1.00 kB` (`0.57 kB` gzip)
- `dist/assets/HistoryPage-mSOWqUkl.js`: `5.10 kB` (`1.60 kB` gzip)
- `dist/assets/ModelPage-ClFxqi_J.js`: `6.21 kB` (`1.74 kB` gzip)
- `dist/assets/LiveSimulator-BorR-wCZ.js`: `10.10 kB` (`3.43 kB` gzip; loaded via `React.lazy` + `IntersectionObserver`)
- `dist/assets/ScorePage-CiGxt98C.js`: `118.55 kB` (`36.47 kB` gzip)
- `dist/assets/index-Dngm1TIP.js`: `314.81 kB` (`99.38 kB` gzip)
- **Total JS across all chunks**: `143.19 kB` gzip (`< 200 KB` gzip); **initial landing entry JS**: `99.38 kB` gzip.

## Responsive Header & Overflow Verification

Verified in headless browser against `http://localhost:4173/`:
- **320x800**: `clientWidth = 304.8px`, `maxRight = 304.8px`, `overflowCount = 0`, Menu visible, desktop nav hidden, subtitle hidden, single-line header (`60px`).
- **360x800**: `clientWidth = 344.8px`, `maxRight = 344.8px`, `overflowCount = 0`, Menu visible, desktop nav hidden, subtitle hidden, single-line header (`60px`).
- **768x800**: `clientWidth = 752.8px`, `maxRight = 752.8px`, `overflowCount = 0`, Menu visible, desktop nav hidden, subtitle hidden, single-line header (`60px`).
- **990x800**: `clientWidth = 975.2px`, `maxRight = 975.2px`, `overflowCount = 0`, desktop nav visible (single-line links `Overview`, `Log a run`, `History`, `Model`), Menu hidden, subtitle single-line (`63.66px`).
- **1280x800**: `clientWidth = 1264.8px`, `maxRight = 1264.8px`, `overflowCount = 0`, desktop nav visible, Menu hidden, single-line header (`63.66px`).
- **1920x800**: `clientWidth = 1904.8px`, `maxRight = 1904.8px`, `overflowCount = 0`, desktop nav visible, Menu hidden, single-line header (`63.66px`).
