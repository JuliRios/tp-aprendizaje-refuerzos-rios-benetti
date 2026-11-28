import sys, nbformat
from nbclient import NotebookClient
for p in sys.argv[1:]:
    nb = nbformat.read(p, as_version=4)
    NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": "notebooks"}}).execute()
    nbformat.write(nb, p); print("ejecutado", p)
