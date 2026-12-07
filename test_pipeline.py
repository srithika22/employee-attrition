from pipeline import load_data, preprocess, train

def test_preprocessing():
    df = load_data.fn()

    X_train, X_test, y_train, y_test = preprocess.fn(df)

    assert len(X_train) > 0
    assert X_train.shape[1] == 7
    assert len(X_train) == len(y_train)
    assert set(y_train.unique()) == {0, 1}

def test_training():
    df = load_data.fn()

    X_train, X_test, y_train, y_test = preprocess.fn(df)

    models = train.fn(X_train, y_train)

    assert len(models) == 2

    for model in models.values():
        pred = model.predict(X_test)
        assert len(pred) == len(y_test)
        assert set(pred).issubset({0, 1})
