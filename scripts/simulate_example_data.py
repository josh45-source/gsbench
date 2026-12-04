"""Simulate the example genotype/phenotype dataset bundled with genopick.

Run from the repository root:

    python scripts/simulate_example_data.py [--out-dir DIR]

By default it overwrites src/genopick/data/example_geno.csv and example_pheno.csv. The
output is fully determined by SEED, so rerunning reproduces the files
exactly.

Design
------
* Genotypes: 400 breeding lines x 2000 biallelic SNPs on 10 chromosomes
  (200 SNPs each). Founder haplotypes carry haplotype blocks (a few
  distinct haplotypes per 4-20 SNP block). Each line's chromosomes are
  mosaics of a small set of founders, with a crossover between adjacent
  SNPs at a fixed probability. This gives the linkage disequilibrium (LD)
  of a real breeding population: high between nearby SNPs, decaying with
  distance.
  Founders come from two partly overlapping sub-populations, which adds
  mild population structure. Lines are mostly inbred (homozygous 0/2), with
  some residual heterozygous segments (dosage 1). There are no missing
  genotypes.
* yield: a purely additive polygenic trait (1000 causal SNPs with small
  normal effects), with heritability h2 = 0.5. Units roughly t/ha.
* height: four moderate-effect QTL that together explain 40% of the genetic
  variance, plus a polygenic background (500 causal SNPs) for the other 60%,
  with h2 = 0.6. Units roughly cm.

Each trait's residual variance is set so the realized heritability in the
sample equals the target exactly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261204

N_LINES = 400
N_CHROM = 10
SNPS_PER_CHROM = 200
N_FOUNDERS_PER_POP = 12
N_SHARED_FOUNDERS = 3
POP_FRACTION = 0.6  # share of lines from sub-population A
CROSSOVER_PROB = 0.02  # between adjacent SNPs; ~4 crossovers per chromosome
RESIDUAL_HET_PROB = 0.15  # chance a chromosome keeps a heterozygous segment
BLOCK_MIN, BLOCK_MAX = 4, 20  # haplotype block length in founders (SNPs)
MUTATION_PROB = 0.02  # per founder SNP

YIELD_H2 = 0.5
YIELD_N_CAUSAL = 1000
HEIGHT_H2 = 0.6
HEIGHT_N_QTL = 4
HEIGHT_QTL_SHARE = 0.4  # of genetic variance
HEIGHT_N_POLYGENIC = 500

OUT_DIR = Path(__file__).resolve().parents[1] / "src" / "genopick" / "data"


def _founders(rng: np.random.Generator) -> tuple[np.ndarray, list[np.ndarray]]:
    """Founder haplotypes (n_founders x n_snps, 0/1) and each sub-population's founder indices.

    Founders already carry haplotype-block structure, as real germplasm does:
    each chromosome is split into blocks of BLOCK_MIN-BLOCK_MAX SNPs, each
    block has 2-4 distinct haplotypes, and every founder carries one of
    them. A small mutation rate keeps LD inside blocks below 1.
    """
    n_snps = N_CHROM * SNPS_PER_CHROM
    n_founders = 2 * N_FOUNDERS_PER_POP - N_SHARED_FOUNDERS
    haplotypes = np.empty((n_founders, n_snps), dtype=np.int8)
    start = 0
    while start < n_snps:
        chrom_end = (start // SNPS_PER_CHROM + 1) * SNPS_PER_CHROM
        stop = min(start + int(rng.integers(BLOCK_MIN, BLOCK_MAX + 1)), chrom_end)
        n_classes = int(rng.integers(2, 5))
        # Each SNP splits the block's haplotype classes into two allele groups.
        classes = rng.integers(0, 2, size=(n_classes, stop - start), dtype=np.int8)
        monomorphic = classes.min(axis=0) == classes.max(axis=0)
        classes[rng.integers(0, n_classes), monomorphic] ^= 1
        class_freqs = rng.dirichlet(np.ones(n_classes))
        haplotypes[:, start:stop] = classes[rng.choice(n_classes, size=n_founders, p=class_freqs)]
        start = stop
    mutations = rng.random(haplotypes.shape) < MUTATION_PROB
    haplotypes ^= mutations.astype(np.int8)

    order = rng.permutation(n_founders)
    pop_a = order[:N_FOUNDERS_PER_POP]
    pop_b = np.concatenate([order[N_FOUNDERS_PER_POP:], order[:N_SHARED_FOUNDERS]])
    return haplotypes, [pop_a, pop_b]


def _mosaic(rng: np.random.Generator, founders: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """One haplotype: per chromosome, a mosaic of founders from `pool`."""
    pieces = []
    for c in range(N_CHROM):
        switches = rng.random(SNPS_PER_CHROM) < CROSSOVER_PROB
        switches[0] = True
        segment_ids = np.cumsum(switches) - 1
        segment_founders = rng.choice(pool, size=segment_ids[-1] + 1)
        cols = c * SNPS_PER_CHROM + np.arange(SNPS_PER_CHROM)
        pieces.append(founders[segment_founders[segment_ids], cols])
    return np.concatenate(pieces)


def simulate_genotypes(rng: np.random.Generator) -> np.ndarray:
    founders, pools = _founders(rng)
    n_snps = founders.shape[1]
    X = np.empty((N_LINES, n_snps), dtype=np.int8)
    for i in range(N_LINES):
        pool = pools[0] if rng.random() < POP_FRACTION else pools[1]
        hap_a = _mosaic(rng, founders, pool)
        hap_b = hap_a.copy()
        # Residual heterozygosity: on some chromosomes, one stretch of the
        # second haplotype comes from a different mosaic.
        other = _mosaic(rng, founders, pool)
        for c in range(N_CHROM):
            if rng.random() < RESIDUAL_HET_PROB:
                start = c * SNPS_PER_CHROM + rng.integers(0, SNPS_PER_CHROM - 20)
                stop = start + rng.integers(10, 40)
                stop = min(stop, (c + 1) * SNPS_PER_CHROM)
                hap_b[start:stop] = other[start:stop]
        X[i] = hap_a + hap_b
    return X


def _scaled_effects(X_centered: np.ndarray, causal: np.ndarray, effects: np.ndarray) -> np.ndarray:
    """Genetic values from `effects` at `causal` SNPs, scaled to mean 0, variance 1."""
    g = X_centered[:, causal] @ effects
    return (g - g.mean()) / g.std()


def _add_noise(rng: np.random.Generator, g: np.ndarray, h2: float) -> np.ndarray:
    """g (unit variance) plus a residual with realized variance (1 - h2) / h2."""
    e = rng.normal(size=g.shape)
    # Remove any sample correlation with g, then scale exactly.
    e = e - g * (e @ g) / (g @ g)
    e = (e - e.mean()) / e.std() * np.sqrt((1 - h2) / h2)
    return g + e


def simulate_traits(rng: np.random.Generator, X: np.ndarray) -> pd.DataFrame:
    Xc = X - X.mean(axis=0)
    maf = np.minimum(X.mean(axis=0) / 2, 1 - X.mean(axis=0) / 2)
    polymorphic = np.flatnonzero(maf > 0.01)

    # yield: additive polygenic.
    causal = rng.choice(polymorphic, size=YIELD_N_CAUSAL, replace=False)
    g_yield = _scaled_effects(Xc, causal, rng.normal(size=YIELD_N_CAUSAL))
    yield_ = _add_noise(rng, g_yield, YIELD_H2)

    # height: a few moderate QTL (common SNPs, spread over chromosomes) plus
    # a polygenic background.
    common = np.flatnonzero(maf > 0.2)
    qtl_chroms = rng.choice(N_CHROM, size=HEIGHT_N_QTL, replace=False)
    qtl = np.array([rng.choice(common[common // SNPS_PER_CHROM == c]) for c in qtl_chroms])
    qtl_weights = np.array([0.4, 0.3, 0.2, 0.1])  # shares of the QTL variance
    g_qtl = np.zeros(N_LINES)
    for snp, w in zip(qtl, qtl_weights):
        z = (Xc[:, snp] - Xc[:, snp].mean()) / Xc[:, snp].std()
        g_qtl += np.sign(rng.normal()) * np.sqrt(w) * z
    g_qtl = (g_qtl - g_qtl.mean()) / g_qtl.std()
    background = rng.choice(np.setdiff1d(polymorphic, qtl), size=HEIGHT_N_POLYGENIC, replace=False)
    g_poly = _scaled_effects(Xc, background, rng.normal(size=HEIGHT_N_POLYGENIC))
    g_height = np.sqrt(HEIGHT_QTL_SHARE) * g_qtl + np.sqrt(1 - HEIGHT_QTL_SHARE) * g_poly
    g_height = (g_height - g_height.mean()) / g_height.std()
    height = _add_noise(rng, g_height, HEIGHT_H2)

    def to_units(values, mean, sd, decimals):
        return np.round(mean + sd * (values - values.mean()) / values.std(), decimals)

    return pd.DataFrame(
        {
            "yield": to_units(yield_, 6.5, 0.9, 2),
            "height": to_units(height, 95.0, 9.0, 1),
        }
    )


def main(out_dir: Path = OUT_DIR) -> None:
    rng = np.random.default_rng(SEED)
    X = simulate_genotypes(rng)
    pheno = simulate_traits(rng, X)

    samples = [f"line_{i:03d}" for i in range(1, N_LINES + 1)]
    markers = [
        f"chr{c + 1:02d}_snp{j + 1:03d}" for c in range(N_CHROM) for j in range(SNPS_PER_CHROM)
    ]
    geno = pd.DataFrame(X, index=samples, columns=markers)
    geno.index.name = "sample"
    pheno.index = samples
    pheno.index.name = "sample"

    out_dir.mkdir(parents=True, exist_ok=True)
    geno.to_csv(out_dir / "example_geno.csv", lineterminator="\n")
    pheno.to_csv(out_dir / "example_pheno.csv", lineterminator="\n")
    print(f"Wrote {geno.shape[0]} lines x {geno.shape[1]} SNPs and {list(pheno.columns)}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory")
    main(parser.parse_args().out_dir)
