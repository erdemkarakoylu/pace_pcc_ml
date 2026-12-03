from phyx.features.bands import select_band_columns

def test_select_band_columns_keeps_order():
    cols = ["foo","Rrs_400","Rrs_410","bar"]
    out = select_band_columns(cols, "pace_like")
    assert out == ["Rrs_400"]  # 410 not in pace_like (10 nm grid), adjust if you include it
