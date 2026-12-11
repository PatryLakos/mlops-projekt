-- Osobna baza na metadane MLflow, obok bazy "mlflow" z tabela predykcje.
-- Skrypty z /docker-entrypoint-initdb.d uruchamiaja sie tylko przy
-- pierwszej inicjalizacji pustego wolumenu (tak jak zmienne POSTGRES_*).
CREATE DATABASE mlflow_backend;
