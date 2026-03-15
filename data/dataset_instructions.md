# MIT-BIH Arrhythmia Dataset — Download Instructions

## Overview

The MIT-BIH Arrhythmia Database is freely available through [PhysioNet](https://physionet.org/content/mitdb/1.0.0/).

| Property | Value |
|----------|-------|
| **Database** | MIT-BIH Arrhythmia Database |
| **PhysioNet ID** | `mitdb` |
| **Version** | 1.0.0 |
| **Total Size** | ~104 MB (48 records) |
| **License** | Open Data Commons Attribution License |

---

## Method 1: Automated Download (Recommended)

After running `bash setup.sh`, the dataset is downloaded automatically. If you skipped that step:

```bash
# Activate your virtual environment first
source venv/bin/activate

# Download MIT-BIH using wfdb Python library
python3 -c "
import wfdb
wfdb.dl_database('mitdb', dl_dir='data/mitdb')
print('Dataset downloaded to data/mitdb/')
"
```

---

## Method 2: Direct PhysioNet Web Download

1. Visit: https://physionet.org/content/mitdb/1.0.0/
2. Click **"Files"** tab
3. Download all `.dat`, `.hea`, and `.atr` files for each record
4. Place them in `data/mitdb/`

---

## Method 3: wget / curl

```bash
mkdir -p data/mitdb
cd data/mitdb

# Download all files for all 48 records
for record in 100 101 102 103 104 105 106 107 108 109 \
              111 112 113 114 115 116 117 118 119 121 \
              122 123 124 200 201 202 203 205 207 208 \
              209 210 212 213 214 215 217 219 220 221 \
              222 223 228 230 231 232 233 234; do
    wget -q "https://physionet.org/files/mitdb/1.0.0/${record}.dat"
    wget -q "https://physionet.org/files/mitdb/1.0.0/${record}.hea"
    wget -q "https://physionet.org/files/mitdb/1.0.0/${record}.atr"
    echo "Downloaded record ${record}"
done
```

---

## Expected Directory Structure

After download, `data/mitdb/` should contain:

```
data/
└── mitdb/
    ├── 100.dat    ← Binary ECG signal data
    ├── 100.hea    ← Header file (metadata)
    ├── 100.atr    ← Annotation file (beat labels)
    ├── 101.dat
    ├── 101.hea
    ├── 101.atr
    ├── ...
    ├── 234.dat
    ├── 234.hea
    └── 234.atr
```

48 records × 3 files = **144 files total**

---

## Verify Download

```bash
python3 -c "
import wfdb
import os

data_dir = 'data/mitdb'
records = [str(r) for r in [100, 101, 103, 105, 106, 107, 108, 109,
           111, 112, 113, 114, 115, 116, 117, 118, 119, 121, 122, 123,
           124, 200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213,
           214, 215, 217, 219, 220, 221, 222, 223, 228, 230, 231, 232,
           233, 234]]

missing = []
for r in records:
    for ext in ['.dat', '.hea', '.atr']:
        fpath = os.path.join(data_dir, r + ext)
        if not os.path.exists(fpath):
            missing.append(fpath)

if missing:
    print(f'Missing {len(missing)} files:')
    for f in missing[:10]:
        print(f'  {f}')
else:
    print(f'All {len(records)} records verified successfully!')

# Test reading one record
record = wfdb.rdrecord(os.path.join(data_dir, '100'))
ann = wfdb.rdann(os.path.join(data_dir, '100'), 'atr')
print(f'Record 100: {record.sig_len} samples, {record.fs} Hz, {len(ann.symbol)} annotations')
"
```

---

## Dataset Statistics

| Record Range | Description |
|--------------|-------------|
| 100–124      | Predominantly normal beats with some arrhythmia |
| 200–234      | Higher proportion of arrhythmia beats |

### Annotation Classes (Raw MIT-BIH)

After downloading, annotations are mapped to AAMI 5-class standard:

| AAMI Class | Raw MIT-BIH Annotations | Description |
|------------|------------------------|-------------|
| N | N, L, R, e, j | Normal & bundle branch blocks |
| S | A, a, J, S | Supraventricular ectopic |
| V | V, E | Ventricular ectopic |
| F | F | Fusion beats |
| Q | /, f, Q, ! | Paced, unknown, unclassifiable |

---

## Citation

When using this dataset, please cite:

```bibtex
@article{moody2001impact,
  title   = {The impact of the MIT-BIH arrhythmia database},
  author  = {Moody, George B and Mark, Roger G},
  journal = {IEEE Engineering in Medicine and Biology Magazine},
  volume  = {20},
  number  = {3},
  pages   = {45--50},
  year    = {2001},
  doi     = {10.1109/51.932724}
}
```

```bibtex
@article{goldberger2000physiobank,
  title   = {PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals},
  author  = {Goldberger, Ary L and others},
  journal = {Circulation},
  volume  = {101},
  number  = {23},
  pages   = {e215--e220},
  year    = {2000}
}
```
