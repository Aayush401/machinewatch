# Third-Party Packages & Dataset Credits

## New Frontend Assets & Icon Packages

| Package | Version | License (verified from `node_modules/.../LICENSE`) | Purpose |
| --- | --- | --- | --- |
| `@fontsource-variable/inter` | `5.3.0` | `OFL-1.1` (SIL Open Font License 1.1) | Self-hosted UI sans-serif variable font (latin subset) |
| `@fontsource-variable/jetbrains-mono` | `5.3.0` | `OFL-1.1` (SIL Open Font License 1.1) | Self-hosted tabular/telemetry monospace variable font (latin subset) |
| `lucide-react` | `1.88.0` | `ISC` (Feather-derived icons under `MIT`) | Individual tree-shaken UI and risk-band SVG icons |
| `wrangler` (devDependency) | `4.171.0` | `MIT OR Apache-2.0` (verified from `package.json`) | Cloudflare Workers static assets CLI (`wrangler.jsonc`) |

All newly added npm packages are licensed under `OFL-1.1`, `ISC`, `MIT`, or `MIT OR Apache-2.0`.

## Backend Authentication Packages

| Package | Version | License (verified from `.dist-info/licenses/LICENSE`) | Purpose |
| --- | --- | --- | --- |
| `PyJWT` | `2.15.1` | `MIT` | HS256 JWT signing and verification |
| `argon2-cffi` | `25.1.0` | `MIT` | Direct Argon2id password hashing (`m=19456`, `t=2`, `p=1`) and rehash checks without wrapper overhead |

## Dataset Attribution
- **Dataset**: AI4I 2020 Predictive Maintenance Dataset (synthetic industrial telemetry)
- **Source**: UCI Machine Learning Repository (`https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset`)
- **License**: **CC BY 4.0** (Creative Commons Attribution 4.0 International — not MIT/ISC/OFL/Apache; attribution is displayed in the application footer and docs)
- **Citation**: S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications," 2020 Third International Conference on Artificial Intelligence for Industries (AI4I), 2020, DOI: `10.24432/C5HS5C`
