from setuptools import setup, Extension
import pybind11

ext_modules = [
    Extension(
        'tree_wrapper',
        sources=['module.cpp', 'VectorCostModel.cpp'],
        include_dirs=[pybind11.get_include()],
        language='c++',
        #extra_compile_args=['-std=c++23', '-O3', '--ffast-math']
    ),
]

setup(
    name='tree_wrapper',
    version='0.1',
    ext_modules=ext_modules,
)
