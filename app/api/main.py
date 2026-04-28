import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from schemas import ClienteInput, PredictionOutput
from app.api.model import carregar_modelo, predizer
from app.api.mlflow_utils import registrar_modelo_no_mlflow


modelo = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Inicializa o modelo e registra no MLflow ao subir a aplicação.

    Parameters
    ----------
    app : FastAPI
        Instância da aplicação.
    """
    global modelo

    model_path = os.getenv("MODEL_PATH", "/models/logistic_regression.pkl")

    try:
        registrar_modelo_no_mlflow(model_path)
        print("modelo registrado no mlflow com sucesso.")
    except Exception as e:
        print(f"aviso: nao foi possivel registrar no mlflow: {e}")

    modelo = carregar_modelo()
    print("modelo carregado com sucesso.")

    yield


app = FastAPI(
    title="datarisk — api de inadimplência",
    description="api para predição de probabilidade de inadimplência de crédito",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def interface(request: Request):
    """
    Renderiza a interface gráfica principal.

    Parameters
    ----------
    request : Request
        Requisição HTTP.

    Returns
    -------
    HTMLResponse
        Página HTML da interface.
    """
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict", response_model=PredictionOutput)
async def predict(cliente: ClienteInput):
    """
    Gera a probabilidade de inadimplência para um cliente.

    Parameters
    ----------
    cliente : ClienteInput
        Dados do cliente para predição.

    Returns
    -------
    PredictionOutput
        Probabilidade e classificação de risco.
    """
    resultado = predizer(modelo, cliente.model_dump())
    return resultado


@app.get("/health")
async def health():
    """
    Endpoint de verificação de saúde da API.

    Returns
    -------
    dict
        Status da API e do modelo.
    """
    return {
        "status": "ok",
        "modelo_carregado": modelo is not None,
    }