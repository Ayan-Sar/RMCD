"""
RMCD: Riemannian Manifold Change Detection
Setup script for package installation
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8") if (this_directory / "README.md").exists() else ""

setup(
    name="rmcd",
    version="1.0.0",
    author="RMCD Authors",
    author_email="",
    description="Riemannian Manifold Change Detection for Remote Sensing",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/rmcd-authors/rmcd",
    project_urls={
        "Bug Tracker": "https://github.com/rmcd-authors/rmcd/issues",
        "Documentation": "https://github.com/rmcd-authors/rmcd#readme",
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Image Processing",
        "Topic :: Scientific/Engineering :: GIS",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    packages=find_packages(exclude=["tests", "tests.*", "scripts", "notebooks"]),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "scikit-learn>=1.0.0",
        "opencv-python>=4.5.0",
        "scikit-image>=0.19.0",
        "Pillow>=8.0.0",
        "matplotlib>=3.4.0",
        "PyYAML>=5.4.0",
        "tqdm>=4.60.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
        ],
        "notebook": [
            "jupyter>=1.0.0",
            "ipywidgets>=7.6.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "rmcd-demo=scripts.run_demo:main",
            "rmcd-benchmark=scripts.benchmark:main",
        ],
    },
    include_package_data=True,
    package_data={
        "rmcd": ["configs/*.yaml"],
    },
)
