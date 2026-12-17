# Source code

The scripts in this folder contain the reusable version of the current IQ-tap
baseline. The notebooks remain useful for explanation and experimentation.

`iqtaps_pipeline.py`:

- loads the four local TEXBAT IQ-tap MAT files;
- labels pre-attack observations as clean;
- aggregates all channels within 2-second epochs, tap by tap;
- evaluates binary and multiclass models using a 10-second blocked split;
- evaluates the binary model on DS7 as an external recording holdout.

The large IQ-tap recordings are not included in this source folder or in the
repository. Put them in `data/raw/iqtaps/` before running the script.

Run from the project root with:

```text
python srcs/iqtaps_pipeline.py
```
