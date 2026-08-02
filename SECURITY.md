# Security policy

Do not open a public issue containing credentials, private datasets, prompt-injection payloads with
real secrets, or unpublished model links. Revoke an exposed token immediately at its provider and
remove it from git history before continuing.

The project treats model output as untrusted text. Deployments must apply authorization and input
validation outside the model; fine-tuning does not create a security boundary.

