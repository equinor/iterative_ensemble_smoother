"""Stage the locked scikit-sparse binding and native licenses for cibuildwheel."""

import hashlib
import io
import os
import shutil
import sys
import tarfile
import tomllib
from pathlib import Path
from urllib.request import urlopen

sources = Path("build/cholmod")
licenses = Path("build/licenses")
sources.mkdir(parents=True, exist_ok=True)
licenses.mkdir(parents=True, exist_ok=True)

packages = tomllib.loads(Path("uv.lock").read_text(encoding="utf-8"))["package"]
package = next(pkg for pkg in packages if pkg["name"] == "scikit-sparse")
sdist = package["sdist"]
with urlopen(sdist["url"], timeout=60) as response:
    data = response.read()
if f"sha256:{hashlib.sha256(data).hexdigest()}" != sdist["hash"]:
    raise ValueError("scikit-sparse source archive does not match uv.lock")

with tarfile.open(fileobj=io.BytesIO(data)) as archive:
    root = f"scikit_sparse-{package['version']}"
    for name, destination in (
        ("sksparse/cholmod.pyx", sources / "cholmod.pyx"),
        (
            "sksparse/cholmod_backward_compatible.h",
            sources / "cholmod_backward_compatible.h",
        ),
        ("LICENSE.txt", licenses / "scikit-sparse.txt"),
    ):
        member = archive.extractfile(f"{root}/{name}")
        assert member is not None
        destination.write_bytes(member.read())

if sys.platform == "darwin":
    prefix = Path(os.environ["IES_SUITESPARSE_PREFIX"])
    shutil.copy(prefix / "LICENSE.txt", licenses / "SuiteSparse.txt")
    shutil.copy(prefix.parent / "libomp/LICENSE.TXT", licenses / "libomp.txt")
    shutil.copy(prefix.parent / "openblas/LICENSE", licenses / "OpenBLAS.txt")
    # Homebrew's OpenBLAS includes LAPACK but ships no LAPACK license notice.
    shutil.copy("tools/licenses/LAPACK.txt", licenses)
    for notice in (prefix.parent / "gcc").glob("COPYING*"):
        shutil.copy(notice, licenses / f"gcc-{notice.name}")
else:
    notices = Path("/usr/share/licenses")
    for library in ("AMD", "CAMD", "CCOLAMD", "CHOLMOD", "COLAMD"):
        shutil.copytree(
            notices / "suitesparse/Licenses" / library,
            licenses / library,
            dirs_exist_ok=True,
        )
    shutil.copytree(notices / "libgcc", licenses / "libgcc", dirs_exist_ok=True)
    # EL8's ATLAS includes LAPACK but ships neither license notice.
    shutil.copytree("tools/licenses", licenses, dirs_exist_ok=True)
