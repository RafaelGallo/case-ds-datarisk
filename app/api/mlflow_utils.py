import os
import joblib
import mlflow
import mlflow.sklearn
from pathlib import Path


def registrar_modelo_no_mlflow(model_path: str, model_name: str = "logistic_regression_inadimplencia"):
    """
    Registra o modelo treinado no MLflow Model Registry.

    Parameters
    ----------
    model_path : str
        Caminho para o arquivo .pkl do modelo.
    model_name : str
        Nome do modelo no MLflow Registry.

    Returns
    -------
    str
        URI do modelo registrado.
    """
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("datarisk-inadimplencia")

    modelo = joblib.load(model_path)

    with mlflow.start_run(run_name="logistic_regression_deploy"):
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("model_path", model_path)
        mlflow.log_metric("roc_auc", 0.6581)
        mlflow.log_metric("recall_inadimplente", 0.7668)
        mlflow.log_metric("avg_precision", 0.0362)

        model_uri = mlflow.sklearn.log_model(
            sk_model=modelo,
            artifact_path="model",
            registered_model_name=model_name,
        ).model_uri

    print(f"modelo registrado no mlflow: {model_uri}")
    return model_uri


def carregar_modelo_do_mlflow(model_name: str = "logistic_regression_inadimplencia", stage: str = "Production"):
    """
    Carrega o modelo do MLflow Model Registry.

    Parameters
    ----------
    model_name : str
        Nome do modelo registrado.
    stage : str
        Estágio do modelo (Production, Staging, None).

    Returns
    -------
    sklearn estimator
        Modelo carregado.
    """
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)

    model_uri = f"models:/{model_name}/{stage}"
    modelo = mlflow.sklearn.load_model(model_uri)

    return modelo