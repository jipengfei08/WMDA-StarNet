# SCB-ST-Dataset4 setup

SCB-ST-Dataset4 is a third-party public dataset and is **not redistributed** in
this repository. Download it from the authors' dataset repository:

https://github.com/Whiffe/SCB-dataset

Place the extracted files under this directory while preserving the relative
paths used by `../../splits/scb_st_dataset4_seed2021.csv`, for example:

```text
datasets/scb_st_dataset4/
├── train/
│   ├── hand-raising/
│   ├── reading/
│   └── writing/
├── val/
│   ├── hand-raising/
│   ├── reading/
│   └── writing/
└── test/
    ├── hand-raising/
    ├── reading/
    └── writing/
```

The original download contains 18,497 images. The paper experiments pooled
these files and then used the committed seed-2021 manifest to obtain 14,797
training, 1,850 validation, and 1,850 test images. The source directory names in
the relative paths do not determine the experimental split; the `split` column
in the manifest does.

If your downloaded release uses different filenames, generate a manifest for
that copy with:

```bash
python scripts/create_scb_st_dataset4_manifest.py \
  --data-dir datasets/scb_st_dataset4 --overwrite
```

Regenerating the manifest preserves the counts and seed but may not reproduce
the exact sample membership committed with this repository.
