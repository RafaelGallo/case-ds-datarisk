"""
Pipeline principal do case Datarisk.
Executa ETL, modelagem e geração da submissão em sequência.
"""

import subprocess
import sys
from pathlib import Path

# caminhos base do projeto
BASE_DIR   = Path(r"G:\Meu Drive\AI_data_lab\datarisk-case-ds-master")
SRC_DIR    = BASE_DIR / "src"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def executar_script(caminho_script):
    """
    Executa um script Python via subprocess e exibe o output em tempo real.

    Parameters
    ----------
    caminho_script : Path
        Caminho absoluto para o script a ser executado.

    Returns
    -------
    None
    """
    print(f"\n{'='*60}")
    print(f"executando: {caminho_script.name}")
    print(f"{'='*60}\n")

    resultado = subprocess.run(
        [sys.executable, str(caminho_script)],
        capture_output=False,
        text=True,
    )

    if resultado.returncode != 0:
        print(f"\nERRO ao executar {caminho_script.name}")
        print(f"código de retorno: {resultado.returncode}")
        sys.exit(resultado.returncode)

    print(f"\n{caminho_script.name} concluído com sucesso.")


def verificar_outputs_etl():
    """
    Verifica se os arquivos gerados pelo ETL existem antes de prosseguir.

    Returns
    -------
    None
    """
    arquivos_esperados = [
        OUTPUT_DIR / "base_modelagem.parquet",
        OUTPUT_DIR / "base_submissao_etl.parquet",
        OUTPUT_DIR / "feature_columns.csv",
    ]

    for arquivo in arquivos_esperados:
        if not arquivo.exists():
            print(f"arquivo não encontrado: {arquivo}")
            sys.exit(1)

    print("outputs do ETL verificados com sucesso.")


def verificar_output_submissao():
    """
    Verifica se o arquivo de submissão foi gerado corretamente.

    Returns
    -------
    None
    """
    arquivo_submissao = OUTPUT_DIR / "submissao_case.csv"

    if not arquivo_submissao.exists():
        print(f"arquivo de submissão não encontrado: {arquivo_submissao}")
        sys.exit(1)

    import pandas as pd
    df = pd.read_csv(arquivo_submissao)

    print(f"\nsubmissao_case.csv gerado com sucesso.")
    print(f"total de clientes: {df.shape[0]}")
    print(f"nulos na probabilidade: {df['probabilidade_inadimplencia'].isna().sum()}")
    print(f"média da probabilidade: {df['probabilidade_inadimplencia'].mean():.4f}")
    print(f"arquivo salvo em: {arquivo_submissao}")


if __name__ == "__main__":
    print("iniciando pipeline datarisk case ds")
    print(f"base dir: {BASE_DIR}")
    print(f"output dir: {OUTPUT_DIR}")

    # etapa 1 — etl
    executar_script(SRC_DIR / "etl.py")
    verificar_outputs_etl()

    # etapa 2 — modelagem
    executar_script(SRC_DIR / "modelagem.py")

    # etapa 3 — submissão
    executar_script(SRC_DIR / "submissao.py")
    verificar_output_submissao()

    print(f"\n{'='*60}")
    print("pipeline concluído com sucesso.")
    print(f"submissao_case.csv salvo em: {OUTPUT_DIR / 'submissao_case.csv'}")
    print(f"{'='*60}")