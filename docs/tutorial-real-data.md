# Tutorial: benchmarking on real data (CIMMYT wheat)

This tutorial runs genopick on a public dataset of real wheat lines: the
CIMMYT wheat data distributed with the R package
[BGLR](https://cran.r-project.org/package=BGLR). genopick does not bundle it,
so you download it and convert it to CSV yourself.

## The dataset

- 599 historical wheat lines from CIMMYT's Global Wheat Program.
- 1279 DArT markers, coded 1/0 for presence/absence. Markers with minor
  allele frequency below 0.05 were already removed, and missing calls were
  imputed.
- Grain yield, averaged in each of 4 mega-environments (columns 1-4 of
  `wheat.Y`), already standardized.
- A pedigree relationship matrix `wheat.A`, which genopick does not use.

### Licence and citation

The data ships inside the BGLR package, which is licensed under the
**GNU GPL-3** (the `License:` field of the package's DESCRIPTION file). The
dataset's help page (`?wheat`) gives the source as the International Maize
and Wheat Improvement Center (CIMMYT), Mexico, and names no separate licence
for the data. Keep the converted files out of your own repositories unless
you comply with the GPL-3, and cite the data if you publish results:

- Crossa J, de los Campos G, Pérez P, et al. (2010). Prediction of genetic
  values of quantitative traits in plant breeding using pedigree and
  molecular markers. *Genetics* 186(2):713-724.
  <https://doi.org/10.1534/genetics.110.118521>
- Pérez P, de los Campos G (2014). Genome-wide regression and prediction
  with the BGLR statistical package. *Genetics* 198(2):483-495.
  <https://doi.org/10.1534/genetics.114.164442>

## 1. Download and convert

You need two CSV files that genopick can read: genotypes (one row per line,
one column per marker, values 0/1/2) and phenotypes (one row per line, one
column per trait). Pick either route.

### Option A: with R

```r
install.packages("BGLR")
library(BGLR)
data(wheat)

lines <- rownames(wheat.Y)          # wheat.X has no row names; rows are in the same order
geno <- 2 * wheat.X                 # presence/absence (0/1) -> homozygous dosage (0/2)
rownames(geno) <- lines
pheno <- wheat.Y
colnames(pheno) <- paste0("env", seq_len(ncol(pheno)))

write.csv(data.frame(sample = lines, geno, check.names = FALSE), "wheat_geno.csv", row.names = FALSE)
write.csv(data.frame(sample = lines, pheno), "wheat_pheno.csv", row.names = FALSE)
```

### Option B: with Python only

Download `wheat.RData` from the BGLR source repository and read it with
[pyreadr](https://github.com/ofajardo/pyreadr):

```bash
pip install pyreadr
```

```bash
curl -L -o wheat.RData https://raw.githubusercontent.com/gdlc/BGLR-R/master/data/wheat.RData
```

Save this as `convert_wheat.py` and run `python convert_wheat.py wheat.RData`:

```python
import sys

import pyreadr

data = pyreadr.read_r(sys.argv[1])
X, Y = data["wheat.X"], data["wheat.Y"]
lines = Y.index.astype(str)  # wheat.X has no row names; rows are in the same order

geno = (2 * X).astype(int)  # presence/absence (0/1) -> homozygous dosage (0/2)
geno.index = lines
geno.index.name = "sample"
geno.to_csv("wheat_geno.csv")

pheno = Y.copy()
pheno.columns = [f"env{i}" for i in range(1, Y.shape[1] + 1)]
pheno.index = lines
pheno.index.name = "sample"
pheno.to_csv("wheat_pheno.csv")
print(f"{geno.shape[0]} lines x {geno.shape[1]} markers; traits {list(pheno.columns)}")
```

It prints `599 lines x 1279 markers; traits ['env1', 'env2', 'env3', 'env4']`.

Why multiply by 2? DArT markers are dominant presence/absence calls on
inbred lines, so a line either carries the fragment or not. genopick expects
allele dosage (0/1/2) and computes minor allele frequency as mean dosage / 2,
so 0/2 coding keeps the MAF filter correct. Predictions do not depend on the
coding, because markers are centered.

## 2. Run the benchmark

```bash
genopick run wheat_geno.csv wheat_pheno.csv --trait env1 --folds 5 --seed 42 --output wheat_env1
```

Repeat with `--trait env2`, `env3` or `env4` for the other environments. Add
`--models GBLUP,RKHS,RF,LGBM` to skip slower models, and `--repeats 5` for
more stable estimates. Open `wheat_env1/report.html` for the plots.

## 3. What to expect

In the published analyses of this dataset, marker-based models predict
grain yield with r of roughly 0.5 in environment 1, and kernel methods such
as RKHS usually do somewhat better than GBLUP. You should see the same
picture. With 599 lines, accuracy varies from fold to fold, so treat small
differences between models with caution. See
[Reading the results](https://github.com/josh45-source/genopick#reading-the-results) for what each metric
means.
