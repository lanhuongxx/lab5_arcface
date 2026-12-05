from scripts.evaluate_lfw import compute_metrics

def test_metrics_count_failures():
    rows=[{'label':1,'status':'ok','predicted':1},
          {'label':0,'status':'ok','predicted':0},
          {'label':1,'status':'error:failed','predicted':None},
          {'label':0,'status':'ok','predicted':1}]
    metrics=compute_metrics(rows, .7)
    assert metrics['pairs_total']==4
    assert metrics['pairs_failed']==1
    assert metrics['end_to_end_success_rate']==.5
    assert metrics['accuracy_scored']==round(2/3,6)
