from mbi.microbench.cases import decode_shapes, dense_shapes, quant_shapes


def test_quant_sweep_includes_the_dispatch_boundaries() -> None:
    quick = quant_shapes(quick=True)
    full = quant_shapes(quick=False)
    assert [shape.rows for shape in quick] == [1, 2, 4]
    assert [shape.rows for shape in full] == [1, 2, 4, 8, 16, 32, 64]
    assert all(shape.k % 64 == 0 for shape in full)


def test_dense_shapes_name_the_three_kernel_families() -> None:
    notes = " ".join(shape.note for shape in dense_shapes(quick=False))
    assert "gemv path" in notes
    assert "gemv_wide" in notes
    assert "split-K" in notes
    assert dense_shapes(quick=True)[0].rows == 1
    assert dense_shapes(quick=False)[-1].k > dense_shapes(quick=True)[-1].k


def test_decode_shapes_cross_the_512_split_only_in_the_full_set() -> None:
    quick = decode_shapes(quick=True)
    full = decode_shapes(quick=False)
    assert 1 in {shape.batch for shape in quick}
    assert any(shape.batch > 1 for shape in quick)
    assert all(shape.seq < 512 for shape in quick)
    assert any(shape.seq > 512 for shape in full)
    assert all(shape.seq % shape.block_size == 0 for shape in full)
