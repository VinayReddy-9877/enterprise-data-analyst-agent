import pandas as pd


def monthly_change(fact, before, after, region='All available'):
    frame = fact[fact.delivered.eq(1) & fact.revenue.notna()]
    if region != 'All available':
        frame = frame[frame.region.eq(region)]
    def snapshot(month):
        return (frame[frame.month.eq(month)].groupby('customer_state').revenue
                .agg(['size', 'sum']).rename(columns={'size': 'orders', 'sum': 'value'}))
    detail = snapshot(before).join(snapshot(after), how='outer', lsuffix='_before', rsuffix='_after').fillna(0)
    n0, n1 = detail.orders_before, detail.orders_after
    a0 = detail.value_before.div(n0.where(n0.ne(0)))
    a1 = detail.value_after.div(n1.where(n1.ne(0)))
    # If a state enters or leaves the period, attribute its entire change to volume.
    a0 = a0.fillna(a1).fillna(0)
    a1 = a1.fillna(a0)
    detail['change_brl'] = detail.value_after - detail.value_before
    detail['volume_effect'] = (n1 - n0) * a0
    detail['order_value_effect'] = n1 * (a1 - a0)
    totals = {'before': float(detail.value_before.sum()), 'after': float(detail.value_after.sum()), 'delta': float(detail.change_brl.sum())}
    return detail.reset_index().sort_values('change_brl'), totals
