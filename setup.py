"""Only the platform wheels build the private CHOLMOD extension."""

import os

from setuptools import Extension, setup

if prefix := os.environ.get("IES_SUITESPARSE_PREFIX"):
    import numpy as np

    setup(
        ext_modules=[
            Extension(
                "iterative_ensemble_smoother._cholmod",
                ["build/cholmod/cholmod.pyx"],
                include_dirs=[np.get_include(), f"{prefix}/include/suitesparse"],
                library_dirs=[f"{prefix}/lib"],
                libraries=["cholmod"],
            )
        ],
        license_files=["COPYING", "build/licenses/**/*"],
    )
else:
    setup()
