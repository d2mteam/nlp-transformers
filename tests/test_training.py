from vnsum.training.schedule import noam_lr


def test_noam_peaks_at_the_end_of_warmup():
    rates = [noam_lr(step, 512, 100) for step in range(1, 400)]
    assert rates.index(max(rates)) + 1 == 100
