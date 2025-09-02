from setuptools import setup, find_packages

setup(
    name="phi3-summarization",
    version="0.1.0",
    author="Your Name",
    description="Phi-3 8B fine-tuning for legal document summarization",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "autotrain-advanced>=0.8.0",
        "datasets>=2.18.0",
        "pandas>=2.0.0",
        "pyyaml>=6.0",
        "rouge-score>=0.1.2",
        "requests>=2.28.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "phi3-setup-data=scripts.setup_data:main",
            "phi3-prepare=scripts.prepare_autotrain_data:main",
            "phi3-train=scripts.simple_train:main",
            "phi3-inference=scripts.simple_inference:main",
        ]
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)