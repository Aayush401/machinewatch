# Authentication & Ownership Design (`docs/AUTH_DESIGN.md`)

## Goals
Add per-user authentication (`users`), scoped prediction ownership (`predictions.user_id`), and an audit trail (`audit_log`) for a portfolio demo without requiring email infrastructure, third-party identity providers, or heavy libraries.

## Core Design Choices & Trade-offs

1. **Username-only accounts (no email / no password reset)**:
   - Accounts identify users solely by normalized lowercase `username` (`^[a-z0-9_.-]{3,32}$`).
   - **Trade-off**: Eliminates PII/email storage and SMTP delivery setup, which means **forgotten passwords cannot be reset**. Users see this notice explicitly before registering.

2. **Argon2id hashing (`argon2-cffi`) with OWASP minimum parameters**:
   - Chosen `argon2-cffi` directly over wrapper packages (`pwdlib[argon2]`) because it exposes Argon2id parameters, embedded-hash verification, and `check_needs_rehash` with minimal dependencies.
   - Parameters match the **OWASP Password Storage Cheat Sheet** minimum: `memory_cost = 19456 KiB` (`19 MiB`), `time_cost = 2`, `parallelism = 1` (`salt_len = 16`, `hash_len = 32`).
   - Unknown usernames execute a dummy Argon2id verify pass so response timing stays comparable.
   - **Password policy**: `10–128` characters, cannot equal the username, and checked against a bundled static list of ~100 well-known weak passwords (**explicitly NOT a Have I Been Pwned / breach check**). No arbitrary character-composition rules.

3. **Short-lived HS256 JWT in `sessionStorage` + React memory (no cookies, no refresh tokens)**:
   - Tokens contain `sub`, `iat`, `exp` (`ACCESS_TOKEN_MINUTES`, default `30`), and `jti`, verified strictly with `algorithms=["HS256"]` and `require=["exp", "sub"]`. Startup refuses to run if `JWT_SECRET` is missing or under `32` bytes.
   - CORS allows `Authorization` with `allow_credentials=False`.
   - **Trade-off (XSS exposure)**: Keeping the JWT in React memory + `sessionStorage` avoids CSRF and cross-site cookie issues across separate Cloudflare + Render origins (`workers.dev` vs. `onrender.com`), **but any injected JavaScript (XSS) running in the origin can read `sessionStorage` and replay the token until expiry**.
   - **Trade-off (no refresh tokens)**: Users log in again after 30 minutes rather than introducing long-lived refresh token rotation/revocation tables.

4. **Single-instance in-memory rate limits & lockout**:
   - `POST /api/v1/auth/register`: `5/hour` per IP (`slowapi`).
   - `POST /api/v1/auth/login`: `10/minute` per IP plus `5` failed logins per normalized username per `15`-minute window returning `429` with `Retry-After`.
   - **Trade-off**: In-memory counters apply per single container process (`--workers 1`) and reset on container restart; multi-replica deployment would require shared Redis storage.

5. **Data isolation & legacy rows**:
   - `POST /api/v1/predict`, `GET /api/v1/predictions`, `GET /api/v1/predictions/{id}`, `GET /api/v1/auth/me`, and `GET /api/v1/me/audit` require a valid Bearer JWT.
   - Unowned or cross-user `GET /api/v1/predictions/{id}` returns `404` (never `403`) to prevent ID probing.
   - Legacy rows inserted before auth (`predictions.user_id IS NULL`) are never returned to any user; [scripts/purge_legacy_rows.py](../scripts/purge_legacy_rows.py) handles dry-run inspection or `--yes` deletion.
   - `POST /api/v1/simulate` and `GET /api/v1/machines` remain anonymous shared demo endpoints.

6. **Audit logging (`audit_log`)**:
   - Records `user.register`, `auth.login.success`, `auth.login.failure` (`details={"reason": "bad_credentials"}` only), and `prediction.create`. Never stores plaintext passwords, hashes, JWTs, or client IP addresses.

## What Is NOT Protected
- **XSS steals active session tokens**: mitigated structurally only by React JSX escaping, no `dangerouslySetInnerHTML`, and zero third-party scripts/CDNs, not by `HttpOnly` cookies.
- **No account recovery**: lost passwords leave old runs inaccessible (and unrecoverable via email).
- **No CAPTCHA or distributed WAF lockout**: distributed credential stuffing across rotating IPs is not blocked beyond single-username `15`-minute lockout on the active container process.
- **Shared demo machines (`DEMO-001..005`)**: `GET /api/v1/machines` is public read-only metadata, and `/simulate` runs anonymously under the IP rate limit (`120/minute`).
