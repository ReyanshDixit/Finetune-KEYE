# Private iPhone access

KeyE can be used on an iPhone without uploading the private model. This is a personal, experimental preview, not production hosting. The Mac remains the model host and must be awake, online, and running the verified KeyE launcher. The private model tag, checksum, system prompt, limits, and release gates are unchanged.

## Connect the devices

1. Install [Tailscale on macOS](https://tailscale.com/docs/install/mac/) and [iOS](https://tailscale.com/docs/install/ios). Sign in with the same personal account. Use a personal tailnet containing only trusted devices; if it has other users, restrict its access policy to the intended owner and devices before serving.
2. Enable MagicDNS and HTTPS using the official [Serve instructions](https://tailscale.com/docs/features/tailscale-serve). Obtain the Mac's exact DNS name from the Tailscale app or `tailscale status --json` (remove its final dot). Do not use a wildcard or a public hostname. HTTPS certificates can publish the DNS hostname in certificate transparency logs; avoid private information in device names.
3. Start the existing verified model on the Mac. From an up-to-date checkout:

   ```sh
   npm --prefix apps/web ci
   python3 -m api.keye_chat --private-mobile-host YOUR_MAC.YOUR_TAILNET.ts.net
   ```

   Replace the placeholder with the observed lowercase hostname. The launcher verifies the same private model and builds the static UI, then serves it on loopback port 4288. The runtime stays on loopback port 8191. It fails if the model or frontend dependencies are missing.
4. On the Mac, in another terminal, run `tailscale serve --bg http://127.0.0.1:4288` (follow the official HTTPS setup prompt if required). Use `tailscale serve status` to confirm the exact private URL and that it is tailnet-only. Never enable Funnel, forward router ports, or expose ports 8191/11434.
   If port 443 already serves another service, preserve it. Use `--private-mobile-https-port 8443` with the launcher and `tailscale serve --bg --https=8443 http://127.0.0.1:4288` instead. Verify the resulting URL includes `:8443`; the preview accepts only that exact HTTPS authority.
5. On the iPhone, connect Tailscale, open that HTTPS URL in Safari, and send a synthetic test message. Disable Tailscale and confirm the URL cannot be reached; reconnect and test again. In Safari choose Share → Add to Home Screen to open a standalone web app.

## Boundaries and updates

- Serve provides the external identity/network boundary. The preview only accepts its exact configured host and same-origin HTTPS chat POSTs. It serves built assets (not the development server or source tree), health checks, and the existing chat SSE route. The existing backend limits and account/device access policy remain necessary.
- Attachments and vision endpoints remain local-only and are not exposed by the mobile preview. Web search retains existing runtime policy. The app has no service worker and does not claim offline inference.
- Both devices use the same verified model and source version. Conversation history remains device-local and is not synchronized. To apply code updates, stop the launcher, pull the verified main branch, and restart the private mobile command; it rebuilds the frontend. No auto-update or public deployment is enabled.
- The Mac's inference load and measured latency remain the same limiting factors. No guaranteed 24/7 uptime is claimed. This does not satisfy the production release gate.
- Rollback: stop the private preview, disable the exact Serve mapping (`tailscale serve --https=443 off` or `tailscale serve --https=8443 off` for the alternate port; consult status first if other services share the port), then start the ordinary loopback launcher. Never reset unrelated tailnet mappings.

## Verification

```sh
python3 apps/web/e2e/test_private_mobile_preview.py
KEYE_SMOKE_HTTPS_PORT=8443 python3 apps/web/e2e/test_private_mobile_preview.py
cd apps/web && npm run typecheck && npm run lint && npm test && npm run build
```

The explicit smoke uses a synthetic fixture runtime, not the private model or a real iPhone. Actual Tailscale access, device authentication, Safari home-screen behavior, and WAN latency must be verified from the user's device after the Mac reconnects.
