# Patches to external code

One `.patch` file per change. Each file starts with a header comment that states:

- which external repository and commit it applies to,
- what it changes,
- why the change cannot live in a wrapper module under `src/ptw_risk/`.

Apply with `git -C external/<repo> apply ../../patches/<file>.patch`.
