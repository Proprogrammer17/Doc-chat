# Acme Engineering Handbook (Excerpt)

## 1. Deployment & Rollback Policy
All production deployments must go through the CI/CD pipeline with automated canary verification.
- Canary traffic starts at 5% for 10 minutes before promoting to 100%.
- **Rollback SLA:** If error rate exceeds 1.0% or p99 latency increases by more than 40% during canary, the on-call engineer must trigger an automated rollback within **5 minutes** of alert firing.
- Manual hotfixes directly on production hosts are strictly prohibited unless approved by the VP of Engineering during a Sev-1 outage.

## 2. Database Migrations
- All schema migrations must be backward-compatible with the currently running application version (expand-and-contract pattern).
- Destructive column drops require a 2-week deprecation window and confirmation from two senior engineers.

## 3. Secrets & Access Control
- API keys and database credentials must never be committed to Git.
- Use short-lived OIDC tokens for CI/CD workloads and rotate service account keys every 90 days.
