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

The committed manifest assigns 14,797 training, 1,850 validation, and 1,850
test images. The test counts match the paper: 998 hand-raising, 585 reading,
and 267 writing images. The `split` column gives the experimental assignment,
and `relative_path` locates each image in the downloaded dataset. See the
[main README](../../README.md) for the split procedure.

If your downloaded release uses different filenames, generate a manifest for
that copy with:

```bash
python scripts/create_scb_st_dataset4_manifest.py \
  --data-dir datasets/scb_st_dataset4 --output datasets/scb_st_dataset4/splits.csv
```

The generator creates a new split for your local copy. A `splits.csv` in the
dataset directory takes precedence over the committed manifest. Use the
committed manifest to keep the public image assignments.
