from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 120)
pd.set_option("display.max_rows", 120)
pd.set_option("display.float_format", "{:.4f}".format)

DATA_DIR = Path(
    r"G:\Meu Drive\AI_data_lab\datarisk-case-ds-master\data"
)

OUTPUT_DIR = Path(
    r"G:\Meu Drive\AI_data_lab\datarisk-case-ds-master\output"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

cadastral = pd.read_parquet(DATA_DIR / "base_cadastral.parquet")
submissao = pd.read_parquet(DATA_DIR / "base_submissao.parquet")
emprestimos = pd.read_parquet(DATA_DIR / "historico_emprestimos.parquet")
parcelas = pd.read_parquet(DATA_DIR / "historico_parcelas.parquet")
print("Base cadastral:", cadastral.shape)
print("Base submissão:", submissao.shape)
print("Histórico empréstimos:", emprestimos.shape)
print("Histórico parcelas:", parcelas.shape)

def converter_colunas_data(df, colunas):
    """
    Converte colunas para datetime, ignorando colunas inexistentes.

    Parameters
    ----------
    df : pd.DataFrame
        Base de dados.
    colunas : list
        Lista de colunas candidatas à conversão.

    Returns
    -------
    pd.DataFrame
        Base com as colunas de data convertidas.
    """
    df = df.copy()

    for coluna in colunas:
        if coluna in df.columns:
            df[coluna] = pd.to_datetime(df[coluna], errors="coerce")

    return df


def resumo_nulos(df, nome_base):
    """
    Calcula e exibe o resumo de valores nulos por coluna.

    Parameters
    ----------
    df : pd.DataFrame
        Base de dados.
    nome_base : str
        Nome da base exibido no relatório.

    Returns
    -------
    pd.DataFrame
        DataFrame com quantidade e percentual de nulos.
    """
    resumo = pd.DataFrame(
        {
            "coluna": df.columns,
            "qtd_nulos": df.isna().sum().values,
            "perc_nulos": df.isna().mean().values,
        }
    )

    resumo["perc_nulos"] = resumo["perc_nulos"].round(4)
    resumo = resumo.sort_values("perc_nulos", ascending=False)

    print(f"Resumo de nulos - {nome_base}")
    display(resumo)

    return resumo


def exibir_cardinalidade_chaves(cadastral, submissao, emprestimos, parcelas):
    """
    Exibe cardinalidades das principais chaves do projeto.

    Parameters
    ----------
    cadastral : pd.DataFrame
        Base cadastral.
    submissao : pd.DataFrame
        Base de submissão.
    emprestimos : pd.DataFrame
        Histórico de empréstimos.
    parcelas : pd.DataFrame
        Histórico de parcelas.

    Returns
    -------
    None
        A função apenas exibe informações.
    """
    print("Clientes únicos - cadastral:", cadastral["id_cliente"].nunique())
    print("Clientes únicos - submissão:", submissao["id_cliente"].nunique())
    print("Clientes únicos - empréstimos:", emprestimos["id_cliente"].nunique())
    print("Clientes únicos - parcelas:", parcelas["id_cliente"].nunique())

    print("\nContratos únicos - empréstimos:", emprestimos["id_contrato"].nunique())
    print("Contratos únicos - parcelas:", parcelas["id_contrato"].nunique())


def validar_integridade_chaves(cadastral, submissao, emprestimos, parcelas):
    """
    Valida relações básicas entre as chaves das bases.

    Parameters
    ----------
    cadastral : pd.DataFrame
        Base cadastral.
    submissao : pd.DataFrame
        Base de submissão.
    emprestimos : pd.DataFrame
        Histórico de empréstimos.
    parcelas : pd.DataFrame
        Histórico de parcelas.

    Returns
    -------
    dict
        Dicionário com indicadores de integridade.
    """
    clientes_submissao_sem_cadastro = submissao.loc[
        ~submissao["id_cliente"].isin(cadastral["id_cliente"]),
        "id_cliente",
    ].nunique()

    clientes_emprestimos_sem_cadastro = emprestimos.loc[
        ~emprestimos["id_cliente"].isin(cadastral["id_cliente"]),
        "id_cliente",
    ].nunique()

    contratos_parcelas_sem_emprestimo = parcelas.loc[
        ~parcelas["id_contrato"].isin(emprestimos["id_contrato"]),
        "id_contrato",
    ].nunique()

    resultado = {
        "clientes_submissao_sem_cadastro": clientes_submissao_sem_cadastro,
        "clientes_emprestimos_sem_cadastro": clientes_emprestimos_sem_cadastro,
        "contratos_parcelas_sem_emprestimo": contratos_parcelas_sem_emprestimo,
    }

    for chave, valor in resultado.items():
        print(f"{chave}: {valor}")

    return resultado

cadastral = converter_colunas_data(
    cadastral,
    [
        "data_nascimento",
    ],
)

submissao = converter_colunas_data(
    submissao,
    [
        "data_solicitacao",
        "data_decisao",
        "data_primeiro_vencimento",
    ],
)

emprestimos = converter_colunas_data(
    emprestimos,
    [
        "data_decisao",
        "data_liberacao",
        "data_primeiro_vencimento",
        "data_ultimo_vencimento",
        "data_ultimo_vencimento_original",
        "data_encerramento",
    ],
)

parcelas = converter_colunas_data(
    parcelas,
    [
        "data_prevista_pagamento",
        "data_real_pagamento",
    ],
)

resumo_cadastral = resumo_nulos(cadastral, "cadastral")
resumo_submissao = resumo_nulos(submissao, "submissao")
resumo_emprestimos = resumo_nulos(emprestimos, "emprestimos")
resumo_parcelas = resumo_nulos(parcelas, "parcelas")