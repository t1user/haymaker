"""Import this module before building a live or historical GC selector."""

from haymaker.contract_selector import GoldComex, register_future_wrapper


class MyGoldComex(GoldComex):
    """Use only June and December while retaining the gold reference date."""

    active_months = [6, 12]


register_future_wrapper("GC", MyGoldComex)
