from setuptools import setup, find_packages
from os import path

here = path.abspath(path.dirname(__file__))

setup(
    name='pyresparser',
    version='1.0.6',
    description='A simple resume parser used for extracting information from resumes',
    long_description=open('README.rst').read(),
    url='https://github.com/OmkarPathak/pyresparser',
    author='Omkar Pathak',
    author_email='omkarpathak27@gmail.com',
    license='GPL-3.0',
    include_package_data=True,
    classifiers=[
        'Intended Audience :: Developers',
        'Topic :: Software Development :: Libraries',
        'License :: OSI Approved :: GNU General Public License v3 (GPLv3)',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: 3.13',
    ],
    packages=find_packages(),
    install_requires=[
        'nltk>=3.9.3',
        'pandas>=3.0.1',
        'numpy>=2.4.3',
        'pdfminer.six>=20260107',
        'docx2txt>=0.9',
        'python-dateutil>=2.9.0',
        'pytz>=2026.1',
        'requests>=2.32.5',
        'pycryptodome>=3.18',
        'six>=1.17.0',
        'tqdm>=4.67.3',
        'google-genai',
        'python-dotenv',
    ],
    extras_require={
        'nlp': ['spacy>=3.8.11'],
    },
    zip_safe=False,
    entry_points={
        'console_scripts': ['pyresparser=pyresparser.command_line:main'],
    }
)