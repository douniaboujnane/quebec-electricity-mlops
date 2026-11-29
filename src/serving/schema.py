def align_to_schema(modele, X):
    metadata = getattr(modele, "metadata", None)
    schema = metadata.get_input_schema() if metadata is not None else None
    if schema is None:
        return X
    types = {col.name: col.type.to_numpy() for col in schema.inputs if col.name in X}
    return X.astype(types)
