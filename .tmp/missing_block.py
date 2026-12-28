import subprocess, sys

repo = subprocess.run(["git","rev-parse","--show-toplevel"], capture_output=True, text=True).stdout.strip()
diff = subprocess.run(["git","diff","2bbf0424^..2bbf0424","--","apps/api/routes_worlds.py"], cwd=repo, capture_output=True, text=True).stdout
lines = diff.splitlines()
print("diff lines:", len(lines))

# The new file has the modular router block at 5190-5234. In the diff, that region is around 7844-7889.
# The fact that the block exists in the '+' side proves the commit preserved it.
# Now verify the binary result: can we import apps.api.routes_worlds and call list_worlds signature?
imported = subprocess.run(
    [".venv/Scripts/python.exe", "-c", "from apps.api.routes_worlds import list_worlds; print('import_ok')"],
    cwd=repo, capture_output=True, text=True
)
print("import:", imported.returncode, imported.stdout.strip(), imported.stderr[:200])

sig = subprocess.run(
    [".venv/Scripts/python.exe", "-c", "import inspect; from apps.api.routes_worlds import list_worlds; print(inspect.signature(list_worlds))"],
    cwd=repo, capture_output=True, text=True
)
print("sig:", sig.returncode, sig.stdout.strip())
print("stderr:", sig.stderr[:200])
