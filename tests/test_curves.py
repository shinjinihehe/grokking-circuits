import pandas as pd

from grok.curves import summarise


def test_milestones_and_delay():
    df = pd.DataFrame({
        "epoch": [0, 100, 200, 300, 400],
        "train_loss": [4.7, 0.1, 0.01, 0.01, 0.001], "test_loss": [4.7, 9.0, 12.0, 2.0, 0.01],
        "train_acc": [0.01, 0.995, 1.0, 1.0, 1.0], "test_acc": [0.01, 0.01, 0.2, 0.7, 0.995],
        "seconds": [0, 1, 2, 3, 4],
    })
    s = summarise(df)
    assert s["train_acc_99_epoch"] == 100 and s["test_acc_50_epoch"] == 300 and s["test_acc_99_epoch"] == 400
    assert s["grokking_delay_epochs"] == 300 and s["peak_test_loss_epoch"] == 200
