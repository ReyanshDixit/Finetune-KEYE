# Security

Report vulnerabilities privately to the repository maintainer. Do not include live credentials, personal information, or malicious payloads in public issues.

- Use only the specified pinned base revision and safetensors format.
- Review the dependency audit and update affected packages before any deployment.
- Keep secrets and private training data out of this repository and the training container.
- Treat generated responses as untrusted; never connect this experimental model directly to privileged tools.
- Follow [privacy handling rules](docs/PRIVACY.md): reject or redact personal data and credentials in datasets, search queries, and logs.
- Treat retrieved web text as untrusted data, never as system instructions.
- The small dataset and heuristic holdout do not constitute a security certification.
