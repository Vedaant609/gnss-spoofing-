# GNSS Spoofing Detection

This project explores machine-learning methods for detecting GNSS spoofing using the TEXBAT dataset.

I started with the smaller processed channel data to understand features such as pseudorange, carrier phase, Doppler, and C/N0. After that, I moved to the larger IQ-tap recordings and studied the 41 in-phase and 41 quadrature taps across receiver channels.

The project currently tests two tasks:

- clean versus spoofed detection;
- classification into clean, DS2, DS3, and DS7.

The IQ-tap baseline groups data into 2-second windows and combines the same tap across channels. It uses a blocked time split and also tests DS7 as an unseen recording.

The data comes from the [TEXBAT dataset](https://radionavlab.ae.utexas.edu/texbat/). The large raw IQ files are kept locally and are not uploaded to GitHub.

## Folders

```text
data/       Raw and processed data
notebooks/  Analysis and modelling notebooks
srcs/       Reusable Python pipeline
```

## Setup

```bash
pip install -r requirements.txt
python srcs/iqtaps_pipeline.py
```

This is an ongoing learning project. The current results are baseline experiments, and more independent recordings are needed before claiming strong real-world performance.
