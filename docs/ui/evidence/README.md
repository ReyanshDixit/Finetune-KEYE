# Phase 2 browser evidence

![Runtime transport with a mock SSE response and usage pill](phase2-runtime.png)

I captured this screenshot in an isolated installed Brave headless profile on macOS, at 1200 × 780 viewport, with reduced motion. The exact source commit was `7a558e510ea80c1a3b823f387a2537ea4c4c8ac5`. The browser opened the actual Vite app and sent a synthetic prompt through the same-origin runtime transport to a loopback fake HTTP server replaying the checked-in success SSE fixture. The browser verified the Complete status, 12/8 usage pill and code copy control with no page errors. No real model, user history, credentials, or external service was involved.

Screenshot SHA-256: `45a5433f9e18e5607738dcd1e54a2a24a2e4fcf920a2dcb30493abafe5709ef4` (55627 bytes).

## Reproduce

The [capture script](capture-phase2.cjs) is the exact test harness used. It starts the verified Vite dev app and a loopback fake server, launches a new temporary Brave profile, and terminates only those test processes. It assumes macOS Brave is installed and ports 8091 and 4174 are free. It uses Node's built-in WebSocket, not a new project dependency. Run inside an isolated scratch directory (the repository must be cloned to `$BASE/repo`):

```sh
cd "$BASE/repo/apps/web"
npm ci --ignore-scripts --no-fund
cp "$BASE/repo/docs/ui/evidence/capture-phase2.cjs" "$BASE/capture-native.cjs"
node "$BASE/capture-native.cjs" "$BASE"
```

Actual capture command exit code: 0. The output confirmed the fake-server response, usage, code control, and no page errors. A preliminary optional Playwright package download failed with ECONNRESET; the installed browser and standalone harness succeeded without adding any repository dependency. This is visual fixture evidence, not proof of live model quality or server-side cancellation.
