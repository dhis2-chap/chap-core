def test_every_test_that_needs_redis_has_the_redis_marker(request):
    """`make test-all` selects the tests that the plain run skips with `-m "slow or redis"`."""
    needs_redis = [item for item in request.session.items if "redis_available" in getattr(item, "fixturenames", ())]
    assert all(item.get_closest_marker("redis") for item in needs_redis)
