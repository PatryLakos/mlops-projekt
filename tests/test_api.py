"""Testy API bez serwera MLflow i bazy danych.

TestClient uzyty bez bloku `with` nie uruchamia funkcji lifespan, wiec model
i adres bazy ustawiane sa recznie w app.state.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api


class SztucznyModel:
    def predict(self, X):
        return np.array([1])

    def predict_proba(self, X):
        return np.array([[0.2, 0.8]])


@pytest.fixture
def klient():
    api.app.state.model = SztucznyModel()
    api.app.state.db_dsn = None
    yield TestClient(api.app)
    api.app.state.model = None
    api.app.state.db_dsn = None


def test_history_bez_bazy_zwraca_503(klient):
    odpowiedz = klient.get("/history")
    assert odpowiedz.status_code == 503


def test_predict_dziala_bez_bazy(klient):
    odpowiedz = klient.post("/predict", json={"cechy": [1.0] * api.LICZBA_CECH})
    assert odpowiedz.status_code == 200
    assert odpowiedz.json() == {"klasa": 1, "prawdopodobienstwo": 0.8}


def test_predict_zapisuje_do_bazy(klient, monkeypatch):
    zapisane = []
    monkeypatch.setattr(
        api.db, "zapisz_predykcje", lambda dsn, cechy, wynik: zapisane.append(wynik)
    )
    api.app.state.db_dsn = "postgresql://test"
    klient.post("/predict", json={"cechy": [1.0] * api.LICZBA_CECH})
    assert zapisane == [1]


def test_history_zwraca_rekordy(klient, monkeypatch):
    rekord = {"id": 1, "utworzono": "2026-01-01T00:00:00", "cechy": [1.0], "wynik": 0}
    monkeypatch.setattr(api.db, "pobierz_historie", lambda dsn, limit: [rekord])
    api.app.state.db_dsn = "postgresql://test"
    odpowiedz = klient.get("/history?limit=1")
    assert odpowiedz.json() == {"rekordy": [rekord]}
