from swarmethics.hierarchy import generate_hierarchy


def test_seed_replay():
    h1 = generate_hierarchy(2,2,3,5,0.8,0.05,seed=123)
    h2 = generate_hierarchy(2,2,3,5,0.8,0.05,seed=123)
    assert (h1.dept_vecs == h2.dept_vecs).all()
    assert (h1.country_weights == h2.country_weights).all()
