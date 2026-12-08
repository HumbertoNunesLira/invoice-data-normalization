"""Reaplica a limpeza do nome canônico (última etapa do pós-processamento) nos CSVs já gerados.

A limpeza (``clean_canonical_name``: vírgula antes de dígito e hífen entre letra e
dígito) antes rodava só na comparação. Agora ela faz parte do pós-processamento,
então os nomes canônicos salvos em ``item_a_normalized``/``item_b_normalized``
precisam passar por ela também. Como é uma função só do texto do nome canônico,
não é preciso chamar o LLM de novo nem reconstruir os campos.

Os CSVs ``*_sem_pos_*`` (ablação sem pós-processamento) ficam como estão.

Uso (de dentro de main_supersaurus/):  python scripts/reaplica_limpeza_canonica.py
"""
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from inference_harness.normalization import clean_canonical_name  # noqa: E402

DADOS = Path(__file__).resolve().parents[1] / "dados"
COLS = ["item_a_normalized", "item_b_normalized"]


def main() -> None:
    arquivos = sorted(DADOS.glob("pairs_normalized*.csv")) + sorted((DADOS / "grupo2").glob("pairs_normalized*.csv"))
    for p in arquivos:
        if "_sem_pos_" in p.name:
            print(f"{p.relative_to(DADOS)}: sem pós-processamento, mantido")
            continue
        df = pd.read_csv(p, dtype=str, encoding="utf-8-sig", keep_default_na=False)
        antes = df[COLS].copy()
        for c in COLS:
            df[c] = df[c].map(clean_canonical_name)
        n = int((antes != df[COLS]).sum().sum())
        if n:
            df.to_csv(p, index=False, encoding="utf-8-sig")
        print(f"{p.relative_to(DADOS)}: {n} nome(s) canônico(s) alterado(s)")


if __name__ == "__main__":
    main()
