## Interactive SPERR Media & IR Sequence Web UI

This repository includes a local, cross-platform **FastAPI + Zero-Build Web UI** for compressing and verifying **standard videos** (`MP4`, `MOV`, `MKV`, `AVI`, `WebM`), **image sequences** (`PNG`, `JPG`, `8/16-bit TIFF`, `BMP`), and **SWIR / MWIR / LWIR / Broadband `*.seq` files** (auto-detecting NorPix StreamPix & FLIR FFF headers, with a manual raw-geometry fallback), including **Roofline-guided multiprocessing** for multi-file batch pipelines.

```bash
pip install -r requirements.txt
python3 scripts/build_sperr.py      # Builds NCAR/SPERR sperr3d with OpenMP into build/sperr/
python3 run_ui.py --port 8000       # Open http://127.0.0.1:8000 in your browser
```

For detailed documentation, see:
- **[Quick Start Guide](docs/QUICKSTART.md)** — complete step-by-step setup from cloning and building `sperr3d` to running tests, launching the UI, and troubleshooting.
- **[Architecture & Software Flowchart](docs/ARCHITECTURE.md)** — end-to-end system flowchart, Roofline multiprocessing design, and module breakdown.
- **[Compression, Decompression & Algorithm Guide](docs/COMPRESSION_AND_ALGORITHM.md)** — step-by-step SPERR pipeline (3D CDF 9/7 DWT, 3D SPECK, Outlier Coding) and where lossy vs. lossless operations are applied.

---

## Introduction

This version of SPERR was created to understand the original paper, which I left the README and most thing untouched.  The idea was that since I had to give 
presentation in class it would be boring because anyone could read the paper and presented the summed up version of the paper.  Many people could read and 
had an understanding of the matter than I could.  Besides, during WWII, Admiral William "Bull" Halsey Jr. once told Admiral Ramond A. Spruance before he 
and his task force set sail to Midway Island, "When you command, command."  This to me, in this scenario, meant, "Be and expert in the topic that I need to 
present.  Nonetheless, just like a good story telling, there must be a major life changing event happened to the main character.

## Purpose
Anyway, instead of scientific data like the original's purpose, this one takes a MPEG video converts it to floating point values by normalizing it from integer
value (0-255) and RGB channels of the image, frame-by-frame to simulate scientifice data.  This was because working of a laptop and not a supercomputer, there 
was not much room for memory storage.  Plus, getting the scientific data to do the job was a pain.  And, this way was more fun to do.  

## Methodology
The sequence of operation
  - Read MP4 video
  - Chop/slice them up to the size that my laptop can handle
  - Normalize the value from integer to floating point
  - Compress all the batches of the converted data (SPERR)
  - Decompress the first slice (SPERR)
  - Normalize the value from floating point to integer
  - Convert the normalized value to MP4 (FFMPEG)
  - Play the video
  - Display the before and after apply SPERR

## Conclusion
This could be done because the original in which SPERR was based on, SPECK, was designed for video compression.  Download and try it for yourself. 

## Note
If it does not work according to AI_README.md, Google AI mode or ChatGPT can help.  Don't aske me.  I would probably have forgotten by then.  :P

##

[![clang-format](https://github.com/NCAR/SPERR/actions/workflows/clang-format.yml/badge.svg)](https://github.com/NCAR/SPERR/actions/workflows/clang-format.yml)
[![unit-test](https://github.com/NCAR/SPERR/actions/workflows/unit-test.yml/badge.svg)](https://github.com/NCAR/SPERR/actions/workflows/unit-test.yml)
[![CodeQL](https://github.com/NCAR/SPERR/actions/workflows/codeql-analysis.yml/badge.svg)](https://github.com/NCAR/SPERR/actions/workflows/codeql-analysis.yml)
[![DOI](https://zenodo.org/badge/225491235.svg)](https://zenodo.org/badge/latestdoi/225491235)


## Overview

SPERR (pronounced like *spur*) is a lossy compressor for scientific data (2D or 3D floating-point data, mostly produced by numerical simulations). 
SPERR has one of the highest coding efficiencies among popular lossy compressors, meaning that it usually uses the least amount of storage
to satisfy a prescribed error tolerance (e.g., a maximum point-wise error tolerance).


Under the hood, SPERR uses wavelet transforms, [SPECK](https://ieeexplore.ieee.org/document/1347192) coding, 
and a custom outlier coding algorithm in its compression pipeline. 
This combination gives SPERR flexibility to compress targetting different quality controls, namely 1) bit-per-pixel (BPP), 
2) peak signal-to-noise ratio (PSNR), and 3) point-wise error (PWE).
The name of SPERR stands for **SP**eck with **ERR**or bounding.

## Quick Build
SPERR requires 1) a working C++ compiler and 2) CMake tools to build. On a Unix-like system, the build steps are the following:

```bash
git clone https://github.com/NCAR/SPERR.git     # clone the repo
mkdir SPERR/build                               # create the build directory
cd SPERR/build                                  # enter the build directory
cmake ..                                        # use cmake to configure the project
cmake -DUSE_OMP=ON ..                           # Optional: enable OpenMP on 3D volumes.
cmake -DENABLE_AVX2=OFF ..                      # Optional: disable AVX2 instructions. The code is slightly faster with AVX2.
cmake -DCMAKE_CXX_STANDARD=17 ..                # Optional: use C++17 rather than C++20. The code is slightly faster with C++20.
cmake -DCMAKE_INSTALL_PREFIX=/my/install/dir .. # Optional: specify a directory to install SPERR. The default is /usr/local .
make -j 8                                       # build the project
ctest .                                         # run unit tests, which should have 100% tests passed
make install                                    # install the library and CLI tools to a specified directory.
```

## Plugin for HDF5
SPERR is available as a *dynamically loaded plugin* for HDF5 with a registered ID of `32028`.
This plugin, H5Z-SPERR, is available at this [repo](https://github.com/NCAR/H5Z-SPERR).

In the Python ecosystem, H5Z-SPERR is available through the [hdf5plugin](https://github.com/silx-kit/hdf5plugin) package.

## Wrapper for Fortran
A Fortran wrapper for SPERR has also been created by [ofmla](https://github.com/ofmla) 
at this [repo](https://github.com/ofmla/fortran-sperr).

## Documentation

SPERR documentation is hosted on Github [Wiki](https://github.com/NCAR/SPERR/wiki) pages. To get started, one might want to
[build SPERR from source](https://github.com/NCAR/SPERR/wiki/Build-SPERR-From-Source) and explore compression and decompression
utilities for [3D and 2D](https://github.com/NCAR/SPERR/wiki/CLI%3A-3D-and-2D-Compression-and-Decompression-Utilities) inputs.
One can also use [spack](https://spack.io/) to install SPERR by a single command `spack install sperr`.
Finally, a collection of canonical scientific data sets is available at [SDRBench](https://sdrbench.github.io/) for testing and evaluation purposes.

SPERR also provides programming [API in C++ and C](https://github.com/NCAR/SPERR/wiki#sperr-c-api).

## Publication

If SPERR benefits your work, please kindly cite [this publication](https://ieeexplore.ieee.org/document/10177487):
```Tex
@INPROCEEDINGS{10177487,
  author={Li, Shaomeng and Lindstrom, Peter and Clyne, John},
  booktitle={2023 IEEE International Parallel and Distributed Processing Symposium (IPDPS)}, 
  title={Lossy Scientific Data Compression With SPERR}, 
  year={2023},
  pages={1007-1017},
  doi={10.1109/IPDPS54959.2023.00104}}
```
(Author's copy is available [here](https://vast.ucar.edu/pdfs/SPERR_IPDPS.pdf).)

## Presentations
- SC'24 Tutorial: Nov 18 2024, Atlanta, GA. ([slides](./handout/SC24-Tutorial-SPERR.pdf) 
  by [lindstro](https://github.com/lindstro))
- FZ Workshop: Feb 15 2024, Sarasota, FL. ([handout and examples](https://vast.ucar.edu/pdfs/Li_FZ2024.pdf))
- SC'23 Tutorial: Nov 13 2023, Denver CO. ([slides](https://vast.ucar.edu/pdfs/Li_SC23_Slides.pdf))
- IPDPS'23: May 18 2023, St. Petersburg, FL. ([slides](https://vast.ucar.edu/pdfs/Li_IPDPS23_Slides.pdf))
