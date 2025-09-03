from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="askanything",
    version="1.0.0",
    author="AskAnything Team",
    author_email="team@askanything.ai",
    description="A retrieval-augmented question answering system",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/askanything/askanything",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "pytest-asyncio>=0.21.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "isort>=5.12.0",
            "mypy>=1.7.0",
        ],
        "gpu": [
            "torch>=2.0.0",
            "faiss-gpu>=1.7.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "askanything-ingest=askanything.ingest.ingester:main",
            "askanything-eval=askanything.eval.evaluate:main",
            "askanything-api=askanything.api.main:main",
        ],
    },
    include_package_data=True,
    package_data={
        "askanything": ["*.json", "*.yaml", "*.yml"],
    },
)
