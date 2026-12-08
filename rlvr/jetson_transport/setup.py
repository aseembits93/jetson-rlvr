from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="jetson-bench-hostmap",
    version="1.0.0",
    ext_modules=[
        CUDAExtension(
            "_jetson_hostmap", ["hostmap.cpp"], extra_compile_args={"cxx": ["-O1", "-g0"]}
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
