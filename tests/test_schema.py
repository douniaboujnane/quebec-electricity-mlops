import numpy as np
import pandas as pd

from src.serving.schema import align_to_schema


class Type:
    def __init__(self, dtype):
        self._dtype = dtype

    def to_numpy(self):
        return np.dtype(self._dtype)


class Colonne:
    def __init__(self, nom, dtype):
        self.name, self.type = nom, Type(dtype)


class Schema:
    def __init__(self, colonnes):
        self.inputs = colonnes


class Metadonnees:
    def __init__(self, schema):
        self._schema = schema

    def get_input_schema(self):
        return self._schema


class Modele:
    def __init__(self, schema):
        self.metadata = Metadonnees(schema)


def test_align_to_schema_convertit_les_entiers_json_vers_le_type_du_modele():
    X = pd.DataFrame({"heure": [7, 8], "lag_24h": [1.0, 2.0]})
    modele = Modele(Schema([Colonne("heure", "int32"), Colonne("lag_24h", "float64")]))

    resultat = align_to_schema(modele, X)

    assert resultat["heure"].dtype == np.int32


def test_align_to_schema_sans_schema_ne_change_rien():
    X = pd.DataFrame({"heure": [7]})

    assert align_to_schema(Modele(None), X) is X
