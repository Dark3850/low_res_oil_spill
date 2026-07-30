# Data layout

**Data availability:** The data used in this study will be made publicly
available once the paper is published. It is intentionally not versioned in
this repository at present. Once released, arrange the data as follows:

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
