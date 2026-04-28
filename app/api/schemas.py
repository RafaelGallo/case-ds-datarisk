from pydantic import BaseModel


class ClienteInput(BaseModel):
    """
    Schema de entrada para predição de inadimplência.

    Parameters
    ----------
    renda_anual : float
        Renda anual declarada do cliente.
    idade : int
        Idade do cliente em anos.
    qtd_contratos_historico : int
        Quantidade de contratos anteriores.
    max_atraso_previos : float
        Maior atraso em dias no histórico.
    perc_atrasos_previos : float
        Percentual de parcelas com atraso no histórico.
    valor_credito : float
        Valor do crédito solicitado.
    qtd_parcelas_planejadas : int
        Quantidade de parcelas do contrato.
    """

    renda_anual: float
    idade: int
    qtd_contratos_historico: int
    max_atraso_previos: float
    perc_atrasos_previos: float
    valor_credito: float
    qtd_parcelas_planejadas: int


class PredictionOutput(BaseModel):
    """
    Schema de saída com a probabilidade de inadimplência.

    Parameters
    ----------
    id_cliente : int
        Identificador do cliente.
    probabilidade_inadimplencia : float
        Probabilidade estimada de inadimplência.
    classificacao : str
        Classificação de risco do cliente.
    """

    probabilidade_inadimplencia: float
    classificacao: str