import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path


def carregar_modelo():
    """
    Carrega o modelo treinado a partir do caminho configurado.

    Returns
    -------
    sklearn estimator
        Modelo carregado.
    """
    model_path = os.getenv("MODEL_PATH", "/models/logistic_regression.pkl")
    modelo = joblib.load(model_path)
    return modelo


def classificar_risco(probabilidade: float) -> str:
    """
    Classifica o cliente por faixa de risco com base na probabilidade.

    Parameters
    ----------
    probabilidade : float
        Probabilidade de inadimplência entre 0 e 1.

    Returns
    -------
    str
        Classificação de risco do cliente.
    """
    if probabilidade < 0.20:
        return "baixo risco"
    elif probabilidade < 0.40:
        return "médio risco"
    elif probabilidade < 0.60:
        return "alto risco"
    return "crítico"


def preparar_features(dados: dict) -> pd.DataFrame:
    """
    Prepara o dicionário de entrada como DataFrame para predição.

    Parameters
    ----------
    dados : dict
        Dicionário com os campos do cliente.

    Returns
    -------
    pd.DataFrame
        DataFrame com uma linha pronta para predição.
    """
    return pd.DataFrame([dados])


def predizer(modelo, dados: dict) -> dict:
    """
    Gera a probabilidade de inadimplência para um cliente.

    Parameters
    ----------
    modelo : sklearn estimator
        Modelo carregado.
    dados : dict
        Dados do cliente.

    Returns
    -------
    dict
        Dicionário com probabilidade e classificação.
    """
    features = preparar_features(dados)
    probabilidade = float(modelo.predict_proba(features)[:, 1][0])
    classificacao = classificar_risco(probabilidade)

    return {
        "probabilidade_inadimplencia": round(probabilidade, 4),
        "classificacao": classificacao,
    }