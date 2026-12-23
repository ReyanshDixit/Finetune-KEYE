# Security

Report vulnerabilities privately to the repository maintainer. Do not include live credentials, personal information, or malicious payloads in public issues.

- Use only the specified pinned base revision and safetensors format.
- Review the dependency audit and update affected packages before any deployment.
- Keep secrets and private training data out of this repository and the training container.
- Treat generated responses as untrusted; never connect this experimental model directly to privileged tools.
- The small dataset and heuristic holdout do not constitute a security certification.
