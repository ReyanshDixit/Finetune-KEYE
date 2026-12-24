# ADR 001: Web chat toolchain

**Status:** Implemented in the Phase 1 draft following the owner’s instruction to complete the chat surface. Repository review and merge remain pending.

## Context

The merged v1 chat-stream and usage contracts are the only wire authority.
The repository has a Python SSE fixture server but no existing web package,
frontend compiler, build system or component-test toolchain. Implementing a
polished accessible chat requires safe display of untrusted Markdown, a
long-list performance budget, and repeatable frontend verification.

## Decision proposed

I pinned these scoped packages in `apps/web/package.json` and its dedicated lockfile; no existing repository dependency was upgraded:

| Package | Reason |
| --- | --- |
| `react`, `react-dom` | Declarative components; state updates batched at animation frames, not per token. |
| `typescript`, `vite`, `@types/react`, `@types/react-dom` | Strict typechecking and reproducible static development build. |
| `react-markdown` | Safe Markdown rendering; do not enable raw HTML or execute code. |
| `@tanstack/react-virtual` | Virtualize dynamic-height conversation rows while preserving scroll anchoring. |
| `vitest`, `jsdom`, `@testing-library/react` | Deterministic unit and accessible component tests. |

CSS opacity/transform transitions and reduced-motion media queries require
no animation dependency. The existing Python mock SSE fixture is used in
Phase 1; no production runtime request or model call. Browser E2E tooling is
deferred to Phase 2 pending review of existing tools and separate approval if
a package is required.

Keep any new package metadata and dedicated lockfile in `apps/web/` only;
no workspace/root lockfile or cross-owner change. No shared lockfile is modified. Stop if an existing shared toolchain appears.

## Alternatives

Native ES modules/CSS would avoid dependencies but require a new approved
typechecking/build approach, handwritten Markdown conversion, and dynamic
virtualization. React/Vite provides a smaller maintainable implementation
for the requested component, test and streaming behavior. Use no animation
library. Do not choose additional packages for cosmetic effects.

## Check commands

The web package now defines these scripts:

```sh
cd apps/web
npm ci
npm run typecheck
npm run lint
npm test
npm run build
```

See `apps/web/package.json` for script definitions and exact versions. Continue to run the merged Python contract and mock transport tests separately.

## Risks and rollback

New dependencies add supply-chain and bundle-size risk. Pin versions,
review licenses and security advisories, keep rendering untrusted output
as data, and document bundle size and test limits. Keep mock transport and
pure stream parser separate from UI so the framework can be replaced.
Revert the web-only implementation PR if the toolchain or UX gate fails.
No changes to model, runtime, training, datasets, evaluation or CI.

No package outside `apps/web/` or separate animation dependency is introduced. Browser E2E tooling remains outside the package until Phase 2.
