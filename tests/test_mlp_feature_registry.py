from etf_prices.mlp.features import candidate_registry, feature_registry


def test_registry_has_unique_stable_feature_ids_and_expected_counts():
    close = feature_registry()
    full = feature_registry(ohlc_available=True)
    assert len(close) == 67
    assert len(full) == 81
    assert len({item.feature_id for item in full}) == len(full)
    assert sum(item.requires_ohlc for item in full) == 14
    candidates = candidate_registry(ohlc_available=True)
    assert len(candidates) == 111
    assert [item.feature_id for item in candidates[:30]] == [f"lag_{n}" for n in range(1, 31)]
    assert len({item.feature_id for item in candidates}) == len(candidates)


def test_registry_retains_mathematically_duplicate_features_as_separate_candidates():
    features = {item.feature_id for item in feature_registry()}
    assert "roc_4obs" in features
    assert "return_geom_4obs_pct" in features
    assert "roc_5obs" in features
    assert "return_geom_5obs_pct" in features
    assert "return_geom_50obs_pct" in features
