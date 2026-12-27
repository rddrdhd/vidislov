# Step 00: Rename czstt to vidislov

**Goal:** the code matches the repository name, before more code depends on the old one.

## Do

- Move `src/czstt/` to `src/vidislov/`; update imports, tests, `pyproject.toml` (name and command),
  `scripts/run.ps1`, `README.md`, `CLAUDE.md` and `LICENSE`.
- Ask the user whether to put their own name in `LICENSE`.
- Search for leftovers of `czstt`, ignoring `.git`, `.venv` and `*.egg-info`.

## Watch out

The old package stays installed in `.venv`. Give the user these commands:

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y czstt
Remove-Item -Recurse src\czstt.egg-info
.\scripts\setup.ps1
```

If `src/czstt/` still exists because of `__pycache__`, it can be deleted too.

## Done when

- `czstt` appears nowhere outside this plan
- The user has run `test.ps1` and `run.ps1` successfully
