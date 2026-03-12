"""Setup configuration for DriftLens."""

from setuptools import setup, find_packages

setup(
    name="driftlens",
    version="1.0.0",
    author="AidenSean",
    description="Real-Time Concept Drift Detection & Visualization for Production ML",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/AidenSean/DriftLens",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "matplotlib>=3.5.0",
        "streamlit>=1.20.0",
        "pandas>=1.4.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Intended Audience :: Science/Research",
    ],
)
