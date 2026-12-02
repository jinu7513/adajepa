from scripts.research_watchdog import log_failure


def test_active_traceback_is_reported():
    assert log_failure('Epoch 2 Train: 5%\nTraceback (most recent call last):\nRuntimeError: CUDA out of memory')


def test_recovered_attempt_is_not_reported():
    assert not log_failure('Traceback (most recent call last):\nRuntimeError\nCOMMAND new attempt\nloading data')
    assert not log_failure('Traceback (most recent call last):\nRuntimeError\nepoch=2 step=100/1000 loss=0.2')


def test_routine_warning_is_not_reported():
    assert not log_failure('Gym has been unmaintained\nUserWarning\nEpoch 2 Train: 50%')
