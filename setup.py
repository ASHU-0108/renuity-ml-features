# setup.py
from setuptools import setup, find_packages

setup(
    name="renuity-ml-features",
    version="1.0.2",
    description="Unified feature engineering for Renuity real-time API and batch ML",
    author="Renuity Data & Engineering",
    packages=find_packages(),
    python_requires=">=3.9",
    # Base dependencies required by BOTH teams (API gets only this)
    install_requires=[
        "tldextract>=3.0.0",
        "tzdata>=2023.3",
        "timezonefinder>=6.0.0",
        "pandas>=1.3.0",
        "numpy>=1.20.0",
        "pgeocode>=0.4.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
        ],
    },
)
