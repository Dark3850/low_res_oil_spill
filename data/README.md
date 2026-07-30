# Data layout

The image data, generated banks, and model checkpoints are intentionally not
versioned. The data will be uploaded once the paper will be published. Arrange local data as follows:

```text
data/
├── subsets/
│   ├── subset_001/
│   │   ├── images/
│   │   └── masks/
│   └── ...
├── clean_background/
│   └── *.png
├── validation/
│   ├── images/
│   └── masks/
└── test/
    ├── images/
    └── masks/
```

Image and mask filenames must match within each pair of directories. Masks are
read as binary foreground/background images.
